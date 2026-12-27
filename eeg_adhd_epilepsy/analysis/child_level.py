#!/usr/bin/env python3
"""Child-level decoding: one example per child, built from all of its windows.

Window-level training gives every window its child's label, so a model lowers its loss by
recognising the training children. Here each child is one example, and its label is used once:

- **mean**: the child's mean frozen embedding in EO, in EC and their difference (EC - EO);
  each block is standardised and reduced by PCA inside the fold, then a logistic regression.
- **attention**: attention-based MIL (Ilse et al. 2018, coco-pipe's ``ABMILClassifier``) pools
  all of a child's EO and EC windows into one vector and classifies it, with one loss per
  child; the attention weights say which windows carry the decision.
- **descriptors**: the child's recording descriptors in EO, in EC and their difference, either
  summarised (each measure averaged over sensors) or reduced by fold-local PCA.
- **early fusion**: the descriptor and embedding blocks in one logistic regression.
- **late fusion**, the pre-specified **headline** and **stacking**: combinations of the
  separate models' out-of-fold scores.

Like the classical decoding, ``run`` validates the config into a plan, loads each condition
scope through the shared loader, and runs every mean, early-fusion and attention model as
one coco-pipe decoding unit (resumable, in ``runs/sweep_runs.json``). Every unit uses the same
children's stratified folds, so all scores are out-of-fold and comparable; the combinations
are then built from the units' saved predictions and every score is evaluated on children
(:func:`~eeg_adhd_epilepsy.analysis.utils.ensemble.evaluate`).
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.decoding import (
    ABMILClassifierConfig,
    CVConfig,
    DecodingUnit,
    ExperimentConfig,
    ReducerConfig,
    Sweep,
    execute_decoding_sweep_streaming,
    rank_average,
    read_sweep,
    safe_group_n_splits,
    stack_oof_predictions,
    unit_predictions,
)
from coco_pipe.io import DataContainer
from coco_pipe.utils import resolve_n_jobs, slug
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from eeg_adhd_epilepsy.analysis.dataset import (
    children_in_all,
    condition_blocks,
    match_groups,
)
from eeg_adhd_epilepsy.analysis.utils.common import apply_unit_qc, pool_containers
from eeg_adhd_epilepsy.analysis.utils.decoding import (
    ChildLevelPlan,
    build_child_level_plan,
    linear_experiment_config,
    load_condition_scope,
    resolve_decoding_paths,
    scientific_config,
    two_label_children,
)
from eeg_adhd_epilepsy.analysis.utils.ensemble import (
    active_proba_columns,
    evaluate,
    unit_column,
)
from eeg_adhd_epilepsy.utils.config import resolve_cli_config
from eeg_adhd_epilepsy.utils.constants import MATCH_PAIR_COL

logger = logging.getLogger(__name__)

Sources = dict[str, dict[str, pd.DataFrame]]  # source -> condition block -> children x features
Saved = dict[str, tuple[Path, pd.DataFrame]]  # unit name -> output_dir, row metadata


# ---------------------------------------------------------------- data


def _filter_loaded(
    loaded: tuple[DataContainer, pd.DataFrame, np.ndarray],
    subjects: set[str],
    subject_col: str,
) -> tuple[DataContainer, pd.DataFrame, np.ndarray]:
    container, meta, label = loaded
    keep = np.flatnonzero(
        np.isin(np.asarray(container.coords[subject_col]).astype(str), list(subjects))
    )
    return container.isel(obs=keep), meta.iloc[keep].reset_index(drop=True), label[keep]


def load_inputs(
    config: Mapping[str, Any], plan: ChildLevelPlan
) -> tuple[
    pd.Series,
    dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    Sources,
    list[str],
    pd.Series | None,
]:
    """Labels per child, each model's windows (X, child, condition), every source's
    condition blocks (each model's embeddings; with a descriptor table, the descriptors
    summarised over sensors and whole), the children left out for having two labels,
    and per-child match pair ids (``None`` when unmatched)."""
    matched = bool(config.get("matched", False))
    subject_col = str(config["subject_col"])
    load_base = {**config, "matched": False} if matched else config

    emb_loaded: dict[str, list[tuple[str, DataContainer, pd.DataFrame, np.ndarray]]] = {}
    for model in plan.embedding_models:
        scope_config = {**load_base, **config["embeddings"], "embedding_model_key": model}
        emb_loaded[model] = [
            (cond, *load_condition_scope(scope_config, cond, plan.target))
            for cond in plan.conditions
        ]

    desc_loaded: list[tuple[str, DataContainer, pd.DataFrame, np.ndarray]] = []
    if config.get("descriptor_table_path"):
        scope_config = {**load_base, **config["descriptors"]}
        for cond in plan.conditions:
            container, meta, label = load_condition_scope(scope_config, cond, plan.target)
            # the descriptor QC of a flat unit of the classical decoding (before matching)
            container, keep = apply_unit_qc(container, container, scope_config)
            meta = meta.iloc[keep].reset_index(drop=True)
            label = label[keep]
            desc_loaded.append((cond, container, meta, label))

    pair_ids: pd.Series | None = None
    if matched:
        all_containers = [c for items in emb_loaded.values() for _, c, _, _ in items] + [
            c for _, c, _, _ in desc_loaded
        ]
        common_ref = children_in_all(all_containers, subject_col)
        pooled_ref = pool_containers(common_ref[: len(plan.conditions)])
        matched_ref = match_groups(
            pooled_ref,
            config["group_filters"],
            config.get("match_covariates"),
            pooled=True,
        )
        group_col = str(plan.target.get("group_col") or config.get("group_col", "patient_group_id"))
        pair_by_child = pd.Series(
            np.asarray(matched_ref.coords[MATCH_PAIR_COL]).astype(str),
            index=pd.Index(np.asarray(matched_ref.coords[group_col]).astype(str)),
            name=MATCH_PAIR_COL,
        )
        pair_ids = pair_by_child[~pair_by_child.index.duplicated()]
        matched_subjects = set(np.asarray(matched_ref.coords[subject_col]).astype(str))
        emb_loaded = {
            model: [
                (cond, *_filter_loaded((c, m, y), matched_subjects, subject_col))
                for cond, c, m, y in items
            ]
            for model, items in emb_loaded.items()
        }
        desc_loaded = [
            (cond, *_filter_loaded((c, m, y), matched_subjects, subject_col))
            for cond, c, m, y in desc_loaded
        ]

    label_children, label_values, windows, sources = [], [], {}, {}
    for model, items in emb_loaded.items():
        parts = []
        for condition, container, meta, label in items:
            child = meta["group_id"].astype(str).to_numpy()
            label_children.append(child)
            label_values.append(label)
            X = np.asarray(container.X, dtype=np.float32).reshape(len(child), -1)
            parts.append((X, child, np.full(len(child), condition)))
            logger.info(
                "%s %s: %d windows, %d children", model, condition, len(child), len(set(child))
            )
        X, child, condition = (np.concatenate(p) for p in zip(*parts, strict=True))
        windows[model] = (X, child, condition)
        sources[model] = condition_blocks(X, child, condition, plan.conditions)

    if desc_loaded:
        frames, child, condition, measure = [], [], [], {}
        for cond, container, meta, label in desc_loaded:
            ids = meta["group_id"].astype(str).to_numpy()
            columns = container.coords["feature"]
            frames.append(pd.DataFrame(container.X, columns=columns))
            measure.update(zip(columns, container.coords["feature_measure"], strict=True))
            label_children.append(ids)
            label_values.append(label)
            child.append(ids)
            condition.append(np.full(len(ids), cond))
        flat = pd.concat(frames, ignore_index=True)
        # no imputation: a column missing in one condition, or with a NaN, is dropped
        flat = flat.loc[:, flat.notna().all()]
        child, condition = np.concatenate(child), np.concatenate(condition)
        summary = flat.T.groupby(pd.Series(measure).loc[flat.columns].to_numpy()).mean().T
        sources["desc-summary"] = condition_blocks(
            summary.to_numpy(), child, condition, plan.conditions
        )
        sources["desc-pca"] = condition_blocks(flat.to_numpy(), child, condition, plan.conditions)
    # a child with two labels has no child-level label: left out of every unit
    all_children = np.concatenate(label_children) if label_children else np.empty(0, dtype=str)
    all_labels = np.concatenate(label_values) if label_values else np.empty(0, dtype=int)
    two_labels = two_label_children(all_children, all_labels)
    excluded = set(two_labels)
    labels = {c: v for c, v in zip(all_children, all_labels, strict=True) if c not in excluded}
    if two_labels:
        logger.warning("%d children with two labels left out: %s", len(two_labels), two_labels)
        windows = {
            model: tuple(a[~np.isin(child, two_labels)] for a in (X, child, condition))
            for model, (X, child, condition) in windows.items()
        }
        sources = {
            source: {
                block: frame.drop(index=two_labels, errors="ignore")
                for block, frame in blocks.items()
            }
            for source, blocks in sources.items()
        }
    labels = pd.Series(labels, name="y").sort_index().astype(int)
    if pair_ids is not None:
        pair_ids = pair_ids.reindex(labels.index)
    return labels, windows, sources, two_labels, pair_ids


def child_folds(
    labels: pd.Series, plan: ChildLevelPlan, pair_ids: pd.Series | None = None
) -> pd.Series:
    """One split of all the children, shared by every unit (pair-grouped when matched)."""
    fold = pd.Series(-1, index=labels.index)
    if pair_ids is not None:
        groups = pair_ids.reindex(labels.index).to_numpy()
        n_splits = safe_group_n_splits(labels, groups, requested=plan.n_splits)
        splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=plan.random_state)
        splits = splitter.split(np.zeros(len(labels)), labels, groups)
    else:
        splitter = StratifiedKFold(plan.n_splits, shuffle=True, random_state=plan.random_state)
        splits = splitter.split(np.zeros(len(labels)), labels)
    for k, (_, test) in enumerate(splits):
        fold.iloc[test] = k
    return fold


def blocks_container(blocks: dict[str, pd.DataFrame], index: pd.Index) -> DataContainer:
    """The children of ``index`` with ``blocks`` side by side, labelled by block."""
    X = np.hstack([block.loc[index].to_numpy(dtype=float) for block in blocks.values()])
    labels = [name for name, block in blocks.items() for _ in range(block.shape[1])]
    return DataContainer(
        X=X,
        dims=("obs", "feature"),
        coords={
            "feature": np.array([f"f{j}" for j in range(X.shape[1])], dtype=object),
            "feature_block": np.array(labels, dtype=object),
        },
        ids=index.to_numpy(),
    )


# ---------------------------------------------------------------- units


def _width(source: str, plan: ChildLevelPlan) -> int | None:
    """The summary descriptors enter whole, every other block reduced by PCA."""
    return None if source == "desc-summary" else plan.n_components


def _pick(sources: Sources, source: str, conditions) -> dict[str, pd.DataFrame]:
    return {f"{source}_{c}": sources[source][c] for c in conditions}


def _unit(
    name: str,
    experiment_config: ExperimentConfig,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    sample_ids: np.ndarray,
    metadata: pd.DataFrame,
    feature_blocks: list[str],
    config: Mapping[str, Any],
    plan: ChildLevelPlan,
    derivative_root: Path,
) -> DecodingUnit:
    method, conditions, source = name.split("|")
    context = {
        "scope": "child",
        "target": plan.target["name"],
        "input_mode": "child_level",
        "unit_name": name,
        "method": method,
        "conditions": conditions,
        "source": source,
    }
    # the child is the independent unit: its id is the subject, one session each
    metadata = metadata.assign(Subject=metadata["group_id"], Session="child")
    return DecodingUnit(
        experiment_config=experiment_config,
        X=X,
        y=y,
        output_dir=derivative_root / "artifacts" / "fits" / f"fit_{slug(name)}",
        context=context,
        run_config={**scientific_config(config), **context},
        groups=groups,
        feature_names=[f"{block}_{j}" for j, block in enumerate(feature_blocks)],
        feature_blocks=feature_blocks,
        sample_ids=sample_ids,
        sample_metadata=metadata,
        overwrite=bool(config["overwrite"]),
        include_p_values=False,
    )


def linear_unit(
    name: str,
    blocks: dict[str, pd.DataFrame],
    widths: dict[str, int | None],
    labels: pd.Series,
    fold: pd.Series,
    config: Mapping[str, Any],
    plan: ChildLevelPlan,
    derivative_root: Path,
) -> DecodingUnit:
    """A logistic regression on ``blocks`` (each standardised and reduced to its width
    inside the fold), on every child that has all of them."""
    children = labels.index
    for frame in blocks.values():
        children = children.intersection(frame.index)
    container = blocks_container(blocks, children)
    ids = children.to_numpy().astype(str)
    return _unit(
        name,
        linear_experiment_config(config, widths),
        container.X,
        labels.loc[children].to_numpy(dtype=int),
        ids,
        ids,
        pd.DataFrame({"sample_id": ids, "group_id": ids, "fold": fold.loc[children].to_numpy()}),
        list(container.coords["feature_block"]),
        config,
        plan,
        derivative_root,
    )


def attention_unit(
    name: str,
    X: np.ndarray,
    child: np.ndarray,
    condition: np.ndarray,
    labels: pd.Series,
    fold: pd.Series,
    config: Mapping[str, Any],
    plan: ChildLevelPlan,
    derivative_root: Path,
) -> DecodingUnit:
    """Attention-based MIL with one bag per child: per fold, the windows are standardised
    and reduced by PCA on the training children, and a condition flag is appended."""
    flag = (condition == plan.conditions[1]).astype(np.float32)[:, None]
    X_aug = np.hstack([np.asarray(X, dtype=np.float32), flag])
    attention = plan.attention
    experiment_config = ExperimentConfig(
        models={
            "abmil": ABMILClassifierConfig(
                n_restarts=int(attention["n_restarts"]),
                max_instances=attention.get("max_instances"),
                max_epochs=int(attention["max_epochs"]),
                patience=int(attention["patience"]),
                random_state=plan.random_state,
            )
        },
        cv=CVConfig(strategy="predefined", fold_col="fold"),
        use_scaler=True,
        reducer=ReducerConfig(
            enabled=True,
            n_components={"window": int(attention["n_components"]), "condition": None},
            random_state=plan.random_state,
        ),
        metrics=list(config.get("metrics", ["accuracy"])),
        n_jobs=1,
        verbose=False,
    )
    sample_ids = np.array(
        [f"{c}|{cond}|{i}" for i, (c, cond) in enumerate(zip(child, condition, strict=True))]
    )
    metadata = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "group_id": child,
            "condition": condition,
            "fold": fold.loc[child].to_numpy(),
        }
    )
    return _unit(
        name,
        experiment_config,
        X_aug,
        labels.loc[child].to_numpy(dtype=int),
        child,
        sample_ids,
        metadata,
        ["window"] * (X_aug.shape[1] - 1) + ["condition"],
        config,
        plan,
        derivative_root,
    )


def _short(condition: str) -> str:
    return condition.split("_")[0]


def unit_batches(
    labels: pd.Series,
    windows: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    sources: Sources,
    fold: pd.Series,
    config: Mapping[str, Any],
    plan: ChildLevelPlan,
    derivative_root: Path,
    saved: Saved,
) -> Iterator[list[DecodingUnit]]:
    """The linear units (each source per condition set, and their early fusions), then
    each model's attention units, recording each unit's output directory and rows in
    ``saved`` (not its data, which is freed once its batch has run)."""
    models = list(windows)
    kinds = [s.removeprefix("desc-") for s in sources if s.startswith("desc-")]
    groups = [[m] for m in models] + ([models] if len(models) > 1 else [])
    batch = []
    for cname, conditions in plan.condition_sets.items():
        for source in sources:
            name = f"mean|{cname}|{source}"
            blocks = _pick(sources, source, conditions)
            widths = dict.fromkeys(blocks, _width(source, plan))
            batch.append(
                linear_unit(name, blocks, widths, labels, fold, config, plan, derivative_root)
            )
        for kind in [None, *kinds]:
            for group in groups:
                if kind is None and len(group) == 1:
                    continue
                parts = group + ([f"desc-{kind}"] if kind else [])
                label = (group[0] if len(group) == 1 else "all") + (f"+desc-{kind}" if kind else "")
                blocks = {
                    k: v for part in parts for k, v in _pick(sources, part, conditions).items()
                }
                widths = {
                    k: _width(part, plan)
                    for part in parts
                    for k in _pick(sources, part, conditions)
                }
                name = f"early|{cname}|{label}"
                batch.append(
                    linear_unit(name, blocks, widths, labels, fold, config, plan, derivative_root)
                )
    for unit in batch:
        _register(saved, unit)
    yield batch
    bags = {_short(c): [c] for c in plan.conditions}
    bags["+".join(bags)] = list(plan.conditions)
    for model in models:
        X, child, condition = windows[model]
        batch = []
        for bag, conditions in bags.items():
            rows = np.isin(child, labels.index) & np.isin(condition, conditions)
            name = f"attention|{bag}|{model}"
            batch.append(
                attention_unit(
                    name,
                    X[rows],
                    child[rows],
                    condition[rows],
                    labels,
                    fold,
                    config,
                    plan,
                    derivative_root,
                )
            )
        for unit in batch:
            _register(saved, unit)
        yield batch


def _register(saved: Saved, unit: DecodingUnit) -> None:
    """Record a unit before it runs, refusing two units with one output directory."""
    output_dir = Path(unit.output_dir)
    if any(output_dir == other for other, _ in saved.values()):
        raise RuntimeError(f"Two child-level units share the output directory {output_dir}.")
    saved[unit.context["unit_name"]] = (output_dir, unit.sample_metadata)


def _fit_id(sweep: Sweep, output_dir: Path) -> str | None:
    """Look up a unit's canonical ``fit`` id in ``sweep.results`` by output directory."""
    results = sweep.results
    if results.empty or not {"fit", "output_dir"}.issubset(results.columns):
        return None
    fits = (
        results.loc[results["output_dir"].astype(str) == str(output_dir), "fit"]
        .dropna()
        .astype(str)
        .unique()
    )
    return str(fits[0]) if len(fits) else None


def unit_scores(sweep: Sweep, fit: str) -> tuple[pd.Series | None, str]:
    """A unit's out-of-fold score per child from its saved fit, or ``None`` and why."""
    rows = sweep.results[sweep.results["fit"] == fit]
    failed = rows[rows["status"] != "success"]
    if not failed.empty:
        return None, str(failed["reason"].iloc[0])
    if rows.empty:
        return None, "no successful run"
    preds = sweep.result(fit).get_predictions()
    ucol = unit_column(preds)
    agg = unit_predictions(preds, unit=ucol, by=())
    score_col = active_proba_columns(preds)[-1]
    return pd.Series(agg[score_col].to_numpy(), index=agg[ucol].astype(str)), ""


def attention_weights(sweep: Sweep, fit: str, meta: pd.DataFrame) -> pd.DataFrame:
    """The attention weight of every window of the test children (mean over restarts)."""
    raw = sweep.result(fit).raw["abmil"]
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "child": meta["group_id"].to_numpy()[test_idx],
                    "window": test_idx,
                    "condition": meta["condition"].to_numpy()[test_idx],
                    "attention": fold_meta["artifacts"]["attention"],
                }
            )
            for test_idx, fold_meta in zip(raw["indices"], raw["metadata"], strict=True)
        ],
        ignore_index=True,
    )


# ---------------------------------------------------------------- combinations


def combinations(
    scores: dict[str, pd.Series],
    sources: Sources,
    models: list[str],
    labels: pd.Series,
    fold: pd.Series,
    config: Mapping[str, Any],
    plan: ChildLevelPlan,
    left_out: dict[str, str],
) -> dict[str, pd.Series]:
    """Late fusions (each child's mean rank over the sources' scores it has), the
    pre-specified headline, and stacking (a combiner learnt on inner out-of-fold scores).
    A combination missing an input is recorded in ``left_out``."""
    first, second = (_short(c) for c in plan.conditions)
    kinds = [s.removeprefix("desc-") for s in sources if s.startswith("desc-")]
    groups = [[m] for m in models] + ([models] if len(models) > 1 else [])
    out = {}
    for cname in plan.condition_sets:
        for kind in [None, *kinds]:
            for group in groups:
                if kind is None and len(group) == 1:
                    continue
                parts = group + ([f"desc-{kind}"] if kind else [])
                label = (group[0] if len(group) == 1 else "all") + (f"+desc-{kind}" if kind else "")
                parts_scores = {p: scores.get(f"mean|{cname}|{p}") for p in parts}
                if any(s is None for s in parts_scores.values()):
                    left_out[f"late|{cname}|{label}"] = "a part failed"
                    continue
                out[f"late|{cname}|{label}"] = rank_average(parts_scores)["score"]

    headline = {
        f"{s}-{c}": scores.get(f"mean|{c}|{s}")
        for s in sources
        if s != "desc-pca"
        for c in (first, second)
    }
    headline |= {f"attention-{m}": scores.get(f"attention|{first}+{second}|{m}") for m in models}
    if any(s is None for s in headline.values()):
        left_out["late|headline|every-input"] = "an input failed"
    else:
        out["late|headline|every-input"] = rank_average(headline)["score"]

    per_condition = {
        f"{s}-{c}": (_pick(sources, s, (c,)), _width(s, plan))
        for s in sources
        if s != "desc-pca"
        for c in (first, second, f"{second}-{first}")
    }
    sets = {"embeddings": [n for n in per_condition if not n.startswith("desc-")]}
    if kinds:
        sets["every-input"] = list(per_condition)
    for label, names in sets.items():
        specs = {}
        for name in names:
            blocks, width = per_condition[name]
            have = labels.index
            for frame in blocks.values():
                have = have.intersection(frame.index)
            specs[name] = (
                blocks_container(blocks, have),
                linear_experiment_config(config, dict.fromkeys(blocks, width)),
            )
        # only the children some input covers: the others would be scored from nothing
        covered = labels.index.intersection(
            pd.Index(np.concatenate([data.ids for data, _ in specs.values()])).unique()
        )
        name = f"stack|{first}+{second}+diff|{label}"
        try:
            out[name] = stack_oof_predictions(
                specs,
                labels.loc[covered],
                fold.loc[covered],
                n_jobs=resolve_n_jobs(int(config["n_jobs"])),
                random_state=plan.random_state,
            )
        except (RuntimeError, ValueError) as error:  # a failed input, a degenerate stratum
            left_out[name] = str(error).splitlines()[0]
            continue
        logger.info("stacking %s done", label)
    return out


def score_table(
    scores: dict[str, pd.Series],
    labels: pd.Series,
    n_permutations: int,
    left_out: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Every score per child, and each score evaluated on the children it scores (a score
    whose children hold one class only is recorded in ``left_out``)."""
    table = pd.DataFrame(scores).assign(y=labels).dropna(how="all", subset=list(scores))
    summary = {}
    for name in scores:
        rows = table[name].notna()
        frame = pd.DataFrame(
            {"child": table.index[rows], "y": table["y"][rows], "score": table[name][rows]}
        )
        try:
            summary[name] = evaluate(frame, n_permutations=n_permutations)
        except ValueError as error:
            left_out[name] = str(error)
    return table, summary


# ---------------------------------------------------------------- run


def run(config: dict[str, Any]) -> Path:
    config = {
        "session_col": "session",
        "n_jobs": -1,
        "verbose": False,
        "overwrite": False,
        **config,
    }
    plan = build_child_level_plan(config)
    _, derivative_root, _, _, config_hash, _, _ = resolve_decoding_paths(
        config, input_mode="child_level"
    )
    labels, windows, sources, two_labels, pair_ids = load_inputs(config, plan)
    for source, frames in sources.items():
        logger.info("%s children: %s", source, {c: len(f) for c, f in frames.items()})
    logger.info("%d children (%.2f positive)", len(labels), labels.mean())
    fold = child_folds(labels, plan, pair_ids=pair_ids)

    saved: Saved = {}
    failures: list[dict[str, Any]] = []
    execute_decoding_sweep_streaming(
        unit_batches(labels, windows, sources, fold, config, plan, derivative_root, saved),
        failures,
        config=config,
        output_root=derivative_root,
        run_metadata={
            "dataset_name": config["dataset_name"],
            "input_mode": "child_level",
            "config_hash": config_hash,
            "run_variant": derivative_root.name,
        },
    )
    sweep = read_sweep(derivative_root)
    scores, left_out, fit_ids = {}, {}, {}
    if two_labels:
        left_out["children with two labels"] = f"{len(two_labels)}: {', '.join(two_labels)}"
    for name, (output_dir, _) in saved.items():
        fit_id = _fit_id(sweep, output_dir)
        if fit_id is None:
            left_out[name] = "no successful run"
            continue
        fit_ids[name] = fit_id
        score, reason = unit_scores(sweep, fit_id)
        if score is None:
            left_out[name] = reason
        else:
            scores[name] = score
    scores |= combinations(scores, sources, list(windows), labels, fold, config, plan, left_out)
    table, summary = score_table(scores, labels, plan.n_permutations, left_out)

    table.to_csv(derivative_root / "scores.csv", index_label="child")
    (derivative_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # what is not in the summary, and why (also in runs/sweep_runs.json for the units)
    (derivative_root / "left_out.json").write_text(json.dumps(left_out, indent=2) + "\n")
    for name, reason in left_out.items():
        logger.warning("%s left out: %s", name, reason)
    first, second = (_short(c) for c in plan.conditions)
    for model in windows:
        name = f"attention|{first}+{second}|{model}"
        if name in scores:
            _, meta = saved[name]
            attention_weights(sweep, fit_ids[name], meta).to_csv(
                derivative_root / f"attention_{model}.csv", index=False
            )
    for name, r in sorted(summary.items(), key=lambda item: -item[1]["auc"]):
        logger.info(
            "%-45s AUC %.3f [%.3f-%.3f] p %.4f BA %.3f n %d",
            name,
            r["auc"],
            r["auc_ci_low"],
            r["auc_ci_high"],
            r["auc_p"],
            r["balanced_accuracy_median_split"],
            r["n_children"],
        )
    return derivative_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cohort_config", required=True, help="Cohort config (configs/cohorts/).")
    parser.add_argument(
        "--analysis_config",
        required=True,
        help="Analysis config (configs/analyses/decoding/child_level.yaml).",
    )
    parser.add_argument("--matched", action="store_true", help="Match the cohort's groups.")
    parser.add_argument("--bids_root", default=None)
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--desc", default="base", choices=["base", "baserejected"])
    parser.add_argument("--target", default=None, help="Override the config's target eval.")
    parser.add_argument("--embedding_derivative_root", required=True)
    parser.add_argument(
        "--embedding_models",
        nargs="+",
        default=None,
        help="Override the config's embedding_models list (e.g. cbramod_seed-0 ...).",
    )
    parser.add_argument(
        "--descriptor_table_path", default=None, help="sensor_recording_features.parquet"
    )
    parser.add_argument("--derivative_root", default=None, help="Decoding output root.")
    parser.add_argument("--n_jobs", type=int, default=None)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    run(
        resolve_cli_config(
            cohort_config=args.cohort_config,
            analysis_config=args.analysis_config,
            matched=args.matched,
            bids_root=args.bids_root,
            metadata=args.metadata,
            desc=args.desc,
            target=args.target,
            embedding_derivative_root=args.embedding_derivative_root,
            embedding_models=args.embedding_models,
            descriptor_table_path=args.descriptor_table_path,
            derivative_root=args.derivative_root,
            n_jobs=args.n_jobs,
            overwrite=args.overwrite,
        )
    )


if __name__ == "__main__":
    main()
