#!/usr/bin/env python3
"""Fine-tuned EEG foundation-model medication contrasts (Stage 22 on GPU).

Runs the six core medication contrasts from ``medication_contrast.py`` using end-to-end
fine-tuned foundation models (full fine-tuning or LoRA) on raw 10 s EEG epochs:

1. ``unmedicated_vs_control`` paired per draw with
2. ``medicated_vs_control`` (against the same matched controls, plus CPU covariate floor),
3. ``axis`` (normalisation index: unmedicated-vs-control model scoring drawn medicated via
   ``X_extra``),
4. ``transfer`` (ADHD index: balanced 2:2 medicated-vs-control model scoring unmedicated
   via ``X_extra``),
5. ``drug_transfer`` (lisdexamfetamine vs controls scoring methylphenidate and vice versa
   via ``X_extra``),
6. ``medicated_vs_unmedicated`` (direct contrast, plus CPU covariate floor).

Each completed ``(draw, fit, condition)`` persists its compact child-score table under
``.parts/`` so interrupted or split-draw GPU jobs resume cleanly and write Stage 22
compatible ``summary.json``, ``draws.csv``, and ``_SUCCESS`` once all draws are present.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from coco_pipe.decoding import (
    CheckpointConfig,
    CVConfig,
    DeviceConfig,
    Experiment,
    ExperimentConfig,
    LoRAConfig,
    NeuralFineTuneConfig,
    TrainerConfig,
    redact_sensitive,
    safe_group_n_splits,
    write_run_status,
)
from coco_pipe.decoding.foundation_models import (
    check_capability,
    normalize_inclusive_endpoint,
)
from coco_pipe.utils import balanced_sample_weights
from filelock import FileLock

from eeg_adhd_epilepsy.analysis.dataset import build_dataset, matched_draw
from eeg_adhd_epilepsy.analysis.medication_contrast import (
    _check_size,
    _interval,
    _labels,
    _match_key,
    _matched_groups,
    _share,
    auc,
    child_groups,
    contrast_scores,
    covariate_block,
    normalisation_index,
    widen_group_filters,
)
from eeg_adhd_epilepsy.analysis.utils.common import require_config
from eeg_adhd_epilepsy.analysis.utils.decoding import (
    MedicationContrastPlan,
    _eval_spec,
    _two_conditions,
    build_loader_args,
    linear_experiment_config,
    oof_predictions,
    prepare_decoding_scope,
    resolve_decoding_paths,
    two_label_children,
)
from eeg_adhd_epilepsy.analysis.utils.ensemble import child_scores, late_fusion
from eeg_adhd_epilepsy.utils.config import resolve_cli_config

logger = logging.getLogger(__name__)

_PART_COLUMNS = ["child", "role", "score"]


@dataclass
class ConditionWindows:
    """Raw EEG epoch windows and child IDs for one condition (EO or EC)."""

    X: np.ndarray
    child_id: np.ndarray
    sfreq: float
    ch_names: list[str]


@dataclass
class FinetuneMedicationContrastPlan:
    """Validated plan for one ``(cohort, desc, model, train_mode)`` run."""

    config: dict[str, Any]
    target: dict[str, Any]
    conditions: list[str]
    model_cfg: dict[str, Any]
    model_name: str
    train_mode: str
    groups: dict[str, dict[str, list[Any]]]
    drugs: dict[str, dict[str, list[Any]]]
    covariates: list[str]
    match: list[str]
    control_ratio: int
    min_group: int
    n_draws: int
    n_splits: int
    random_state: int
    floor_plan: MedicationContrastPlan


def build_plan(config: Mapping[str, Any]) -> FinetuneMedicationContrastPlan:
    """Validate ``config`` for one model and one training mode."""
    models = require_config(dict(config), "models", expected_type=list)
    if len(models) != 1:
        raise ValueError(f"Expected exactly one model in config['models']; got {len(models)}.")
    model_cfg = dict(models[0])
    model_name = str(model_cfg.get("name", model_cfg["model_key"]))

    train_modes = require_config(dict(config), "train_modes", expected_type=list, cast_str=True)
    if len(train_modes) != 1:
        raise ValueError(
            f"Expected exactly one train_mode in config['train_modes']; got {train_modes}."
        )
    train_mode = train_modes[0]

    groups = dict(require_config(dict(config), "groups", expected_type=dict))
    if missing := {"control", "unmedicated", "medicated"} - set(groups):
        raise ValueError(f"groups must define {sorted(missing)}.")
    drugs = dict(require_config(dict(config), "drugs", expected_type=dict))
    if len(drugs) != 2:
        raise ValueError(f"drugs must define two drugs; got {sorted(drugs)}.")

    covariates = [str(c) for c in require_config(dict(config), "covariates", expected_type=list)]
    match = [str(c) for c in config.get("match", covariates) or []]
    if unknown := set(match) - set(covariates):
        raise ValueError(f"match names covariates {sorted(unknown)} not in covariates.")

    seed = int(config["random_state"])
    floor_cfg = {
        "models": dict(require_config(dict(config), "covariate_model", expected_type=dict)),
        "tuning": dict(config.get("covariate_tuning") or {}),
        "random_state": seed,
        "metrics": ["accuracy"],
    }
    linear_experiment_config(floor_cfg, None)
    target = _eval_spec(config)
    conditions = _two_conditions(config)
    control_ratio = int(config.get("control_ratio", 2))
    min_group = int(config.get("min_group", 20))
    n_draws = int(config.get("n_draws", 5))

    floor_plan = MedicationContrastPlan(
        config=floor_cfg,
        target=target,
        conditions=conditions,
        embedding_models=[],
        groups=groups,
        drugs=drugs,
        covariates=covariates,
        match=match,
        control_ratio=control_ratio,
        min_group=min_group,
        n_draws=n_draws,
        n_repeats=1,
        n_components=None,
        random_state=seed,
    )
    return FinetuneMedicationContrastPlan(
        config=dict(config),
        target=target,
        conditions=conditions,
        model_cfg=model_cfg,
        model_name=model_name,
        train_mode=train_mode,
        groups=groups,
        drugs=drugs,
        covariates=covariates,
        match=match,
        control_ratio=control_ratio,
        min_group=min_group,
        n_draws=n_draws,
        n_splits=int((config.get("cv") or {}).get("n_splits", 5)),
        random_state=seed,
        floor_plan=floor_plan,
    )


def load_condition_windows(
    config: Mapping[str, Any],
    plan: FinetuneMedicationContrastPlan,
    metadata: pd.DataFrame | None = None,
) -> tuple[dict[str, ConditionWindows], pd.DataFrame]:
    """Load raw EEG epoch windows per condition and deduplicated child metadata.

    Enforces one earliest recording per child (via ``build_dataset``), minimum windows
    per child, inclusive-endpoint window normalization, and drops any child carrying
    two medication/group labels across conditions (matching Stage 22).
    """
    label_columns = list(
        dict.fromkeys(
            [
                *(c for filters in plan.groups.values() for c in filters),
                *(c for filters in plan.drugs.values() for c in filters),
            ]
        )
    )
    columns = list(dict.fromkeys([*label_columns, *plan.covariates]))
    model_cfg = plan.model_cfg
    model_key = str(model_cfg["model_key"])

    loader_args = build_loader_args(
        config,
        input_mode="raw",
        layout_mode="sensor",
        segment_duration=float(model_cfg["segment_duration"]),
        overlap=float(model_cfg["overlap"]),
        use_derivatives=bool(model_cfg["use_derivatives"]),
    )
    loader_args.representation = "epoch"
    loader_args.matched = False

    windows: dict[str, ConditionWindows] = {}
    rows: list[pd.DataFrame] = []
    group_col = str(plan.target.get("group_col", config.get("group_col", "patient_group_id")))

    for condition in plan.conditions:
        container = build_dataset(loader_args, metadata, condition, target_col=None)
        sfreq = float(container.meta["sfreq"])
        container, window_reason = normalize_inclusive_endpoint(
            container,
            segment_duration=float(model_cfg["segment_duration"]),
            expected_sfreq=sfreq,
            model_key=model_key,
            on_mismatch=model_cfg["window_mismatch_policy"],
        )
        if container is None:
            raise RuntimeError(f"Window length mismatch for {model_key}: {window_reason}")
        selected, _, _, scope_meta, _ = prepare_decoding_scope(
            container,
            plan.target,
            scope=condition,
            group_col=group_col,
            session_col=str(config.get("session_col", "session")),
            subject_col=str(config["subject_col"]),
            requested_splits=plan.n_splits,
        )
        child = scope_meta["group_id"].astype(str).to_numpy()
        cond_short = condition.split("_")[0]
        windows[cond_short] = ConditionWindows(
            X=np.asarray(selected.X, dtype=np.float32),
            child_id=child,
            sfreq=sfreq,
            ch_names=[str(v) for v in selected.coords["channel"]],
        )
        frame = pd.DataFrame(
            {c: np.asarray(selected.coords[c]).astype(str) for c in columns}, index=child
        )
        rows.append(frame.assign(_child=child).drop_duplicates(["_child", *label_columns])[columns])

    meta = pd.concat(rows)
    two_labels = two_label_children(
        meta.index, meta[label_columns].itertuples(index=False, name=None)
    )
    if two_labels:
        logger.warning("%d children with two labels left out: %s", len(two_labels), two_labels)
        drop_set = set(two_labels)
        for cond_short, cw in list(windows.items()):
            keep = np.asarray([c not in drop_set for c in cw.child_id], dtype=bool)
            windows[cond_short] = ConditionWindows(
                X=cw.X[keep], child_id=cw.child_id[keep], sfreq=cw.sfreq, ch_names=cw.ch_names
            )
        meta = meta.drop(index=two_labels)
    deduped = meta[~meta.index.duplicated()].copy()
    deduped.attrs["n_children_two_labels"] = len(two_labels)
    return windows, deduped


def _fit_condition(
    cond_data: ConditionWindows,
    y_children: pd.Series,
    groups_children: pd.Series | None,
    extra_children: pd.Index | None,
    plan: FinetuneMedicationContrastPlan,
    fit_seed: int,
) -> pd.DataFrame:
    """Fine-tune one condition's 5-fold CV model and score optional outside children."""
    present = pd.Index(pd.unique(cond_data.child_id))
    have = y_children.index.intersection(present)
    ys_child = y_children.loc[have]
    if ys_child.nunique() < 2 or ys_child.value_counts().min() < plan.n_splits:
        return pd.DataFrame(columns=_PART_COLUMNS)

    gs_child = (
        groups_children.loc[have].astype(str)
        if groups_children is not None
        else pd.Series(have.astype(str), index=have)
    )
    if safe_group_n_splits(ys_child, gs_child, requested=plan.n_splits) < plan.n_splits:
        return pd.DataFrame(columns=_PART_COLUMNS)

    train_mask = np.isin(cond_data.child_id, have.to_numpy())
    X_fit = cond_data.X[train_mask]
    child_fit = cond_data.child_id[train_mask]
    y_fit = ys_child.reindex(child_fit).to_numpy(dtype=int)
    g_fit = gs_child.reindex(child_fit).to_numpy()
    sw_fit = (
        balanced_sample_weights(y_fit, child_fit)
        if plan.config.get("sample_weight") == "group"
        else None
    )

    X_extra, child_extra = None, None
    if extra_children is not None:
        extra_have = extra_children.intersection(present)
        if len(extra_have):
            extra_mask = np.isin(cond_data.child_id, extra_have.to_numpy())
            X_extra = cond_data.X[extra_mask]
            child_extra = cond_data.child_id[extra_mask]

    model_cfg = plan.model_cfg
    trainer = {
        **plan.config["training_defaults"][plan.train_mode],
        **model_cfg["trainer"][plan.train_mode],
    }
    neural = NeuralFineTuneConfig(
        model_key=str(model_cfg["model_key"]),
        backend=model_cfg["backend"],
        train_mode=plan.train_mode,
        trainer=TrainerConfig(**trainer),
        device=DeviceConfig(device=model_cfg.get("device", plan.config["device"])),
        checkpoints=CheckpointConfig(output_dir=None),
        lora=(LoRAConfig(**model_cfg["lora"]) if plan.train_mode == "lora" else None),
        sfreq=cond_data.sfreq,
        ch_names=cond_data.ch_names,
        backend_kwargs=dict(model_cfg["backend_kwargs"]),
        class_weight=plan.config.get("class_weight"),
    )
    group_key = "match_pair" if groups_children is not None else "group_id"
    exp_cfg = ExperimentConfig(
        task="classification",
        tag=f"{plan.model_name}_{plan.train_mode}",
        random_state=fit_seed,
        models={f"{plan.model_name}_{plan.train_mode}": neural},
        cv=CVConfig(
            strategy="stratified_group_kfold",
            n_splits=plan.n_splits,
            shuffle=True,
            random_state=fit_seed,
            group_key=group_key,
        ),
        metrics=["roc_auc"],
        use_scaler=False,
        sample_weight=None,
        return_estimator=False,
        n_jobs=1,
        verbose=bool(plan.config.get("verbose", False)),
    )
    sample_metadata = pd.DataFrame(
        {
            "Subject": child_fit,
            "Session": "01",
            "group_id": child_fit,
            "match_pair": g_fit,
        }
    )
    result = Experiment(exp_cfg).run(
        X_fit,
        y_fit,
        groups=g_fit,
        feature_names=cond_data.ch_names,
        sample_metadata=sample_metadata,
        inferential_unit="Group_id",
        sample_weight=sw_fit,
        X_extra=X_extra,
    )
    oof = child_scores(oof_predictions(result))
    parts = [
        pd.DataFrame({"child": oof["child"].astype(str), "role": "oof", "score": oof["score"]})
    ]
    if X_extra is not None and child_extra is not None:
        extra_proba = result.get_extra_predictions(aggregate="mean")
        extra_scores = pd.Series(extra_proba[:, -1], index=child_extra).groupby(level=0).mean()
        parts.append(
            pd.DataFrame(
                {
                    "child": extra_scores.index.astype(str),
                    "role": "extra",
                    "score": extra_scores.to_numpy(dtype=float),
                }
            )
        )
    del result
    gc.collect()
    return pd.concat(parts, ignore_index=True)


def _write_part(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _fuse_conditions(
    parts: Mapping[str, pd.DataFrame],
    index: pd.Index,
    *,
    role: str | None = None,
) -> pd.Series:
    per_cond: dict[str, pd.Series] = {}
    for cond, frame in parts.items():
        sub = frame if role is None else frame[frame["role"] == role]
        if not sub.empty:
            per_cond[cond] = pd.Series(
                sub["score"].to_numpy(dtype=float), index=sub["child"].astype(str)
            )
    if not per_cond:
        return pd.Series(np.nan, index=index, dtype=float)
    return late_fusion(per_cond).reindex(index)


def _match_shares(used: Sequence[str]) -> dict[str, float]:
    return pd.Series(list(used), dtype=object).value_counts(normalize=True).to_dict()


def _build_contrast_draws(
    meta: pd.DataFrame, plan: FinetuneMedicationContrastPlan
) -> tuple[dict[str, pd.Index], dict[str, dict[str, Any]]]:
    """Deterministically build matched draws and per-draw fit definitions for all contrasts."""
    members = child_groups(meta, plan)
    control, unmedicated, medicated = (members[g] for g in ("control", "unmedicated", "medicated"))
    ref_name, other_name = plan.drugs
    ref_drug, other_drug = members[ref_name], members[other_name]
    seed, match, ratio = plan.random_state, plan.match, plan.control_ratio

    specs: dict[str, dict[str, Any]] = {}

    # 1 + 2 + 3: unmedicated_vs_control, medicated_vs_control, and axis (shared draw)
    try:
        _check_size(plan, unmedicated, medicated, control)
        draws = []
        ref = meta.loc[unmedicated]
        for d in range(plan.n_draws):
            rng = np.random.default_rng(seed + 1000 + d)
            controls, ctrl_sets, controls_used = matched_draw(
                meta.loc[control], ref, rng, match, ratio=ratio
            )
            chosen_med, chosen_sets, drawn_used = matched_draw(meta.loc[medicated], ref, rng, match)
            y_ref = _labels(unmedicated, controls)
            y_med = _labels(chosen_med, controls)
            g_ref = _matched_groups(unmedicated, ctrl_sets)
            g_med = _matched_groups(chosen_sets, ctrl_sets)
            draws.append(
                {
                    "controls": controls,
                    "chosen_med": chosen_med,
                    "y_ref": y_ref,
                    "y_med": y_med,
                    "g_ref": g_ref,
                    "g_med": g_med,
                    "controls_used": _match_key(controls_used),
                    "drawn_used": _match_key(drawn_used),
                    "fits": {
                        "unmed_vs_ctrl": (y_ref, g_ref, chosen_med, seed + 1000 + d),
                        "med_vs_ctrl": (y_med, g_med, None, seed + 1500 + d),
                    },
                }
            )
        specs["unmed_med"] = {"draws": draws}
    except ValueError as err:
        specs["unmed_med"] = {"skipped": str(err)}

    # 6: direct medicated_vs_unmedicated
    try:
        _check_size(plan, unmedicated, medicated)
        draws = []
        ref = meta.loc[unmedicated]
        for d in range(plan.n_draws):
            rng = np.random.default_rng(seed + 2000 + d)
            chosen, chosen_sets, used = matched_draw(meta.loc[medicated], ref, rng, match)
            y = _labels(unmedicated, chosen)
            g = _matched_groups(unmedicated, chosen_sets)
            draws.append(
                {
                    "y": y,
                    "g": g,
                    "used": _match_key(used),
                    "fits": {"med_vs_unmed": (y, g, None, seed + 2000 + d)},
                }
            )
        specs["med_vs_unmed"] = {"draws": draws}
    except ValueError as err:
        specs["med_vs_unmed"] = {"skipped": str(err)}

    # 4: transfer (balanced 2:2 medicated vs controls scoring unmedicated)
    try:
        _check_size(plan, unmedicated, medicated, control)
        draws = []
        ref = meta.loc[unmedicated]
        for d in range(plan.n_draws):
            rng = np.random.default_rng(seed + 4000 + d)
            controls, ctrl_sets, controls_used = matched_draw(
                meta.loc[control], ref, rng, match, ratio=ratio
            )
            chosen, chosen_sets, drawn_used = matched_draw(
                meta.loc[medicated], ref, rng, match, ratio=ratio
            )
            y_med = _labels(chosen, controls)
            y_unmed = _labels(unmedicated, controls)
            g = _matched_groups(chosen_sets, ctrl_sets)
            draws.append(
                {
                    "controls": controls,
                    "chosen": chosen,
                    "y_med": y_med,
                    "y_unmed": y_unmed,
                    "controls_used": _match_key(controls_used),
                    "drawn_used": _match_key(drawn_used),
                    "fits": {"transfer": (y_med, g, unmedicated, seed + 4000 + d)},
                }
            )
        specs["transfer"] = {"draws": draws}
    except ValueError as err:
        specs["transfer"] = {"skipped": str(err)}

    # 5: drug_transfer (lisdexamfetamine <-> methylphenidate via controls)
    try:
        _check_size(plan, ref_drug, other_drug, control)
        draws = []
        ref = meta.loc[ref_drug]
        for d in range(plan.n_draws):
            rng = np.random.default_rng(seed + 5000 + d)
            controls, ctrl_sets, controls_used = matched_draw(
                meta.loc[control], ref, rng, match, ratio=ratio
            )
            chosen, chosen_sets, drawn_used = matched_draw(meta.loc[other_drug], ref, rng, match)
            y_ref = _labels(ref_drug, controls)
            y_other = _labels(chosen, controls)
            g_ref = _matched_groups(ref_drug, ctrl_sets)
            g_other = _matched_groups(chosen_sets, ctrl_sets)
            draws.append(
                {
                    "controls": controls,
                    "chosen": chosen,
                    "y_ref": y_ref,
                    "y_other": y_other,
                    "controls_used": _match_key(controls_used),
                    "drawn_used": _match_key(drawn_used),
                    "fits": {
                        "ref_drug_vs_ctrl": (y_ref, g_ref, chosen, seed + 5000 + d),
                        "other_drug_vs_ctrl": (y_other, g_other, ref_drug, seed + 5500 + d),
                    },
                }
            )
        specs["drug_transfer"] = {"draws": draws}
    except ValueError as err:
        specs["drug_transfer"] = {"skipped": str(err)}

    return members, specs


def _expected_part_paths(
    parts_dir: Path,
    specs: Mapping[str, Mapping[str, Any]],
    cond_names: Sequence[str],
    n_draws: int,
) -> list[Path]:
    paths: list[Path] = []
    for entry in specs.values():
        if "skipped" in entry:
            continue
        for d in range(n_draws):
            for fit_name in entry["draws"][d]["fits"]:
                for cond in cond_names:
                    paths.append(parts_dir / f"draw{d}_{fit_name}_{cond}.parquet")
    return paths


def _summarize(
    parts_dir: Path,
    meta: pd.DataFrame,
    members: Mapping[str, pd.Index],
    specs: Mapping[str, Mapping[str, Any]],
    cond_names: Sequence[str],
    plan: FinetuneMedicationContrastPlan,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Assemble Stage 22 compatible ``summary.json`` and ``draws.csv`` from ``.parts/``."""
    floor = {"covariates": covariate_block(meta, plan.floor_plan)}
    unmedicated = members["unmedicated"]
    ref_name, other_name = plan.drugs
    ref_drug = members[ref_name]
    summary: dict[str, Any] = {}
    draws_df: dict[str, Any] = {}
    all_matched: list[str] = []

    def load_fit(d: int, fit_name: str) -> dict[str, pd.DataFrame]:
        return {
            cond: pd.read_parquet(parts_dir / f"draw{d}_{fit_name}_{cond}.parquet")
            for cond in cond_names
        }

    # 1 + 2 + 3: unmedicated_vs_control, medicated_vs_control, and axis
    um = specs["unmed_med"]
    if "skipped" in um:
        summary["unmedicated_vs_control"] = {"skipped": um["skipped"]}
        summary["axis"] = {"skipped": um["skipped"]}
    else:
        ref_aucs, med_aucs, floor_aucs = [], [], []
        norm_idx, axis_unmed_aucs, axis_med_aucs = [], [], []
        ctrl_used, drawn_used = [], []
        for d, row in enumerate(um["draws"]):
            unmed_parts = load_fit(d, "unmed_vs_ctrl")
            med_parts = load_fit(d, "med_vs_ctrl")
            score_ref_only = _fuse_conditions(unmed_parts, row["y_ref"].index, role="oof")
            score_med_only = _fuse_conditions(med_parts, row["y_med"].index, role="oof")
            score_axis = _fuse_conditions(unmed_parts, row["y_ref"].index.union(row["chosen_med"]))
            ref_aucs.append(auc(row["y_ref"], score_ref_only))
            med_aucs.append(auc(row["y_med"], score_med_only))
            floor_aucs.append(
                auc(
                    row["y_ref"],
                    contrast_scores(floor, row["y_ref"], plan.floor_plan, groups=row["g_ref"]),
                )
            )
            norm_idx.append(
                normalisation_index(score_axis, row["controls"], unmedicated, row["chosen_med"])
            )
            axis_unmed_aucs.append(auc(row["y_ref"], score_axis))
            axis_med_aucs.append(auc(row["y_med"], score_axis))
            ctrl_used.append(row["controls_used"])
            drawn_used.append(row["drawn_used"])
        diff = np.asarray(ref_aucs, dtype=float) - np.asarray(med_aucs, dtype=float)
        shares = {"controls": _match_shares(ctrl_used), "drawn": _match_shares(drawn_used)}
        summary["unmedicated_vs_control"] = {
            "reference_auc": _interval(ref_aucs),
            "drawn_auc": _interval(med_aucs),
            "difference": _interval(diff),
            "share_of_draws_reference_higher": _share(diff, 0.0),
            "covariates_auc": _interval(floor_aucs),
            "n_reference": int(len(unmedicated)),
            "n_controls": int(plan.control_ratio * len(unmedicated)),
            "n_draws": int(len(ref_aucs)),
            "realised_match_shares": shares,
        }
        summary["axis"] = {
            "normalisation_index": _interval(norm_idx),
            "unmedicated_vs_control_auc": _interval(axis_unmed_aucs),
            "medicated_vs_control_auc": _interval(axis_med_aucs),
            "realised_match_shares": shares,
        }
        draws_df["unmedicated_vs_control"] = ref_aucs
        draws_df["medicated_vs_control"] = med_aucs
        draws_df["unmedicated_vs_control_controls_matched_on"] = ctrl_used
        draws_df["unmedicated_vs_control_drawn_matched_on"] = drawn_used
        draws_df["normalisation_index"] = norm_idx
        draws_df["axis_controls_matched_on"] = ctrl_used
        draws_df["axis_drawn_matched_on"] = drawn_used
        all_matched.extend(ctrl_used + drawn_used)

    # 6: medicated_vs_unmedicated
    direct = specs["med_vs_unmed"]
    if "skipped" in direct:
        summary["medicated_vs_unmedicated"] = {"skipped": direct["skipped"]}
    else:
        aucs, floor_aucs, used = [], [], []
        for d, row in enumerate(direct["draws"]):
            parts = load_fit(d, "med_vs_unmed")
            score = _fuse_conditions(parts, row["y"].index, role="oof")
            aucs.append(auc(row["y"], score))
            floor_aucs.append(
                auc(row["y"], contrast_scores(floor, row["y"], plan.floor_plan, groups=row["g"]))
            )
            used.append(row["used"])
        interval = _interval(aucs)
        summary["medicated_vs_unmedicated"] = {
            "auc_median": interval["median"],
            "auc_95": interval["95"],
            "share_of_draws_above_chance": _share(aucs, 0.5),
            "covariates_auc_median": _interval(floor_aucs)["median"],
            "n_positive": int(len(unmedicated)),
            "n_draws": int(len(aucs)),
            "realised_match_shares": _match_shares(used),
        }
        draws_df["medicated_vs_unmedicated"] = aucs
        draws_df["medicated_vs_unmedicated_matched_on"] = used
        all_matched.extend(used)

    # 4: transfer (ADHD index)
    tr = specs["transfer"]
    if "skipped" in tr:
        summary["transfer"] = {"skipped": tr["skipped"]}
    else:
        adhd_idx, med_aucs, unmed_aucs, ctrl_used, drawn_used = [], [], [], [], []
        for d, row in enumerate(tr["draws"]):
            parts = load_fit(d, "transfer")
            score = _fuse_conditions(parts, row["y_med"].index.union(unmedicated))
            adhd_idx.append(normalisation_index(score, row["controls"], row["chosen"], unmedicated))
            med_aucs.append(auc(row["y_med"], score))
            unmed_aucs.append(auc(row["y_unmed"], score))
            ctrl_used.append(row["controls_used"])
            drawn_used.append(row["drawn_used"])
        shares = {"controls": _match_shares(ctrl_used), "drawn": _match_shares(drawn_used)}
        summary["transfer"] = {
            "adhd_index": _interval(adhd_idx),
            "medicated_vs_control_auc": _interval(med_aucs),
            "unmedicated_vs_control_auc": _interval(unmed_aucs),
            "realised_match_shares": shares,
        }
        draws_df["adhd_index"] = adhd_idx
        draws_df["transfer_controls_matched_on"] = ctrl_used
        draws_df["transfer_drawn_matched_on"] = drawn_used
        all_matched.extend(ctrl_used + drawn_used)

    # 5: drug_transfer
    dt = specs["drug_transfer"]
    if "skipped" in dt:
        summary["drug_transfer"] = {"skipped": dt["skipped"]}
    else:
        other_on_ref, ref_on_other, ref_aucs, other_aucs = [], [], [], []
        ctrl_used, drawn_used = [], []
        for d, row in enumerate(dt["draws"]):
            on_ref = _fuse_conditions(
                load_fit(d, "ref_drug_vs_ctrl"), row["y_ref"].index.union(row["chosen"])
            )
            on_other = _fuse_conditions(
                load_fit(d, "other_drug_vs_ctrl"), row["y_other"].index.union(ref_drug)
            )
            other_on_ref.append(
                normalisation_index(on_ref, row["controls"], ref_drug, row["chosen"])
            )
            ref_on_other.append(
                normalisation_index(on_other, row["controls"], row["chosen"], ref_drug)
            )
            ref_aucs.append(auc(row["y_ref"], on_ref))
            other_aucs.append(auc(row["y_other"], on_other))
            ctrl_used.append(row["controls_used"])
            drawn_used.append(row["drawn_used"])
        shares = {"controls": _match_shares(ctrl_used), "drawn": _match_shares(drawn_used)}
        summary["drug_transfer"] = {
            f"{other_name}_on_{ref_name}_axis_index": _interval(other_on_ref),
            f"{ref_name}_on_{other_name}_axis_index": _interval(ref_on_other),
            f"{ref_name}_vs_control_auc": _interval(ref_aucs),
            f"{other_name}_vs_control_auc": _interval(other_aucs),
            "realised_match_shares": shares,
        }
        draws_df[f"{other_name}_on_{ref_name}_axis"] = other_on_ref
        draws_df[f"{ref_name}_on_{other_name}_axis"] = ref_on_other
        draws_df["drug_transfer_controls_matched_on"] = ctrl_used
        draws_df["drug_transfer_drawn_matched_on"] = drawn_used
        all_matched.extend(ctrl_used + drawn_used)

    summary["matched_on"] = list(plan.match)
    summary["realised_match_shares"] = _match_shares(all_matched)
    summary["n_children"] = {name: int(len(idx)) for name, idx in members.items()}
    summary["n_children_two_labels"] = int(meta.attrs.get("n_children_two_labels", 0))
    summary["model_key"] = plan.model_name
    summary["train_mode"] = plan.train_mode
    return summary, pd.DataFrame(draws_df)


def run(
    config: dict[str, Any],
    *,
    draws: Sequence[int] | None = None,
    summarize_only: bool = False,
) -> Path:
    """Execute fine-tuned medication contrasts for one ``(cohort, desc, model, train_mode)``."""
    config = widen_group_filters({"session_col": "session", "n_jobs": 1, **config})
    plan = build_plan(config)
    _, derivative_root, _, metadata, *_ = resolve_decoding_paths(
        config, input_mode="finetune_medication_contrast"
    )
    derivative_root.mkdir(parents=True, exist_ok=True)
    parts_dir = derivative_root / ".parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    _write_text_atomic(
        derivative_root / "config_used.yaml",
        yaml.safe_dump(redact_sensitive(config), sort_keys=False),
    )

    windows, meta = load_condition_windows(config, plan, metadata=metadata)
    cond_names = list(windows)
    members, specs = _build_contrast_draws(meta, plan)

    if not summarize_only:
        sample_cw = windows[cond_names[0]]
        capability = check_capability(
            str(plan.model_cfg["model_key"]),
            train_mode=plan.train_mode,
            sfreq=sample_cw.sfreq,
            ch_names=sample_cw.ch_names,
            backend=plan.model_cfg["backend"],
            backend_kwargs=plan.model_cfg["backend_kwargs"],
        )
        if capability.status != "available":
            raise RuntimeError(capability.reason)

        active_draws = list(range(plan.n_draws)) if draws is None else [int(d) for d in draws]
        bad_draws = [d for d in active_draws if d < 0 or d >= plan.n_draws]
        if bad_draws:
            raise ValueError(f"Requested draws {bad_draws} outside 0..{plan.n_draws - 1}.")
        overwrite = bool(config.get("overwrite", False))

        for entry in specs.values():
            if "skipped" in entry:
                continue
            for d in active_draws:
                for fit_name, (y_ch, g_ch, extra_ch, fit_seed) in entry["draws"][d]["fits"].items():
                    for cond in cond_names:
                        part_path = parts_dir / f"draw{d}_{fit_name}_{cond}.parquet"
                        if part_path.is_file() and not overwrite:
                            continue
                        frame = _fit_condition(windows[cond], y_ch, g_ch, extra_ch, plan, fit_seed)
                        _write_part(part_path, frame)

    expected = _expected_part_paths(parts_dir, specs, cond_names, plan.n_draws)
    with FileLock(str(derivative_root / ".summarize.lock")):
        missing = [p.name for p in expected if not p.is_file()]
        if missing:
            if summarize_only:
                raise FileNotFoundError(
                    f"Cannot summarize {derivative_root}: {len(missing)} parts missing "
                    f"(e.g. {missing[:3]})."
                )
            logger.info(
                "Saved partial draws under %s (%d/%d parts complete).",
                derivative_root,
                len(expected) - len(missing),
                len(expected),
            )
            return derivative_root

        summary, draws_frame = _summarize(parts_dir, meta, members, specs, cond_names, plan)
        draws_csv = derivative_root / "draws.csv"
        tmp_csv = draws_csv.with_name(f".draws.csv.tmp.{os.getpid()}")
        draws_frame.to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, draws_csv)
        _write_text_atomic(derivative_root / "summary.json", json.dumps(summary, indent=2) + "\n")
        write_run_status(derivative_root, "SUCCESS")
        logger.info("Fine-tuned medication contrasts written to %s", derivative_root)
    return derivative_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cohort_config", required=True, help="Cohort config (configs/cohorts/).")
    parser.add_argument(
        "--analysis_config",
        default="configs/analyses/decoding/finetune_medication_contrast.yaml",
        help="Analysis config.",
    )
    parser.add_argument("--bids_root", default=None)
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--desc", default="base", help="Epoch variant: base or baserejected.")
    parser.add_argument("--derivative_root", default=None)
    parser.add_argument("--model_key", default=None, help="Run one model of the analysis config.")
    parser.add_argument(
        "--train_mode", default=None, help="Run one train mode (full or lora) of the config."
    )
    parser.add_argument("--n_draws", type=int, default=None, help="Total number of matched draws.")
    parser.add_argument(
        "--draws",
        nargs="+",
        type=int,
        default=None,
        help="Subset of draw indices (0..n_draws-1) to run in this job.",
    )
    parser.add_argument(
        "--match",
        default=None,
        help="Comma-separated covariates to match draws on, or 'none' for random draws.",
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Refit existing .parts/ files instead of resuming.",
    )
    parser.add_argument(
        "--summarize_only",
        action="store_true",
        help="Skip fitting and write summary.json/draws.csv from existing .parts/.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = resolve_cli_config(
        cohort_config=args.cohort_config,
        analysis_config=args.analysis_config,
        bids_root=args.bids_root,
        desc=args.desc,
        metadata=args.metadata,
        derivative_root=args.derivative_root,
        overwrite=args.overwrite,
    )
    if args.n_draws is not None:
        config["n_draws"] = args.n_draws
    if args.match is not None:
        config["match"] = (
            []
            if args.match.strip().lower() in ("", "none")
            else [c.strip() for c in args.match.split(",") if c.strip()]
        )

    models = list(config["models"])
    if args.model_key:
        models = [m for m in models if str(m.get("name", m["model_key"])) == args.model_key]
        if not models:
            parser.error(f"model_key '{args.model_key}' is not declared in the analysis config.")

    train_modes = list(config["train_modes"])
    if args.train_mode:
        if args.train_mode not in train_modes:
            parser.error(f"train_mode '{args.train_mode}' is not in {train_modes}.")
        train_modes = [args.train_mode]

    for model_cfg in models:
        for train_mode in train_modes:
            run(
                {**config, "models": [model_cfg], "train_modes": [train_mode]},
                draws=args.draws,
                summarize_only=args.summarize_only,
            )


if __name__ == "__main__":
    main()
