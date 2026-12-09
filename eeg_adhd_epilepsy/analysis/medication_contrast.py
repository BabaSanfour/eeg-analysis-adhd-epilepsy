#!/usr/bin/env python3
"""Does stimulant medication bring ADHD children's EEG towards that of controls?

Children (one first recording each) are controls, unmedicated ADHD or medicated ADHD, and
the medicated ones take one of two drugs (``groups`` and ``drugs`` of the analysis config,
written like a cohort's group filters). Each child is described by its mean frozen
foundation-model embedding per condition (EO, EC), and every contrast is decoded the same
way: the config's logistic regression per model and condition (fold-local scaling, PCA, via
:class:`coco_pipe.decoding.Experiment`), rank-averaged over those that the child has, out of
fold over repeated stratified 5-fold splits.

Groups of different size or make-up are never compared directly. Where a contrast is
set against a smaller group (``reference``), each of many draws takes controls with the
reference's make-up in every cell of the ``match`` covariates, ``control_ratio`` times its
size, and the larger ADHD group at the reference's size and make-up; the reference and the
drawn group are each set against the same drawn controls, so they differ only in medication
and the covariates carry nothing. Each contrast also gets the AUC of all the ``covariates``
alone, its floor.

The cohort is any ADHD-vs-controls config (a family or stratum of
``configs/cohorts/medicated_adhd_vs_controls/pooled``) with its ADHD group widened to every
ADHD child, medicated or not, by the config's ``widen_group_filters`` rule. Like the
classical decoding, ``run`` validates the config into a plan and loads each condition scope
through the shared loader; the draws are fitted in memory (thousands of throwaway fits) and
summarised in ``summary.json`` and ``draws.csv``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from coco_pipe.decoding import (
    CVConfig,
    Experiment,
    redact_sensitive,
    safe_group_n_splits,
    write_run_status,
)
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from eeg_adhd_epilepsy.analysis.dataset import matched_draw, rows_matching
from eeg_adhd_epilepsy.analysis.utils.decoding import (
    MedicationContrastPlan,
    build_medication_contrast_plan,
    linear_experiment_config,
    load_condition_scope,
    oof_predictions,
    resolve_decoding_paths,
)
from eeg_adhd_epilepsy.analysis.utils.ensemble import late_fusion
from eeg_adhd_epilepsy.utils.config import resolve_cli_config

logger = logging.getLogger(__name__)


def widen_group_filters(config: Mapping[str, Any]) -> dict[str, Any]:
    """Copy ``config`` with the ``widen_group_filters.drop`` columns removed from each group
    filter that matches ``widen_group_filters.where`` (the ADHD group: every ADHD child)."""
    rule = config["widen_group_filters"]
    where = {k: [str(v) for v in values] for k, values in rule["where"].items()}

    def matches(group):
        return all([str(v) for v in group.get(k, [])] == values for k, values in where.items())

    return {
        **config,
        "group_filters": [
            {k: v for k, v in group.items() if k not in rule["drop"]}
            if matches(group)
            else dict(group)
            for group in config["group_filters"]
        ],
    }


def child_groups(meta: pd.DataFrame, plan: MedicationContrastPlan) -> dict[str, pd.Index]:
    """The children of each group and, among the medicated, of each drug."""
    members = {
        name: meta.index[rows_matching(meta, filters, len(meta))]
        for name, filters in plan.groups.items()
    }
    for name, filters in plan.drugs.items():
        members[name] = members["medicated"].intersection(
            meta.index[rows_matching(meta, filters, len(meta))]
        )
    return members


def _check_size(plan: MedicationContrastPlan, *groups) -> None:
    if min(len(g) for g in groups) < plan.min_group:
        raise ValueError(
            f"A group has fewer than {plan.min_group} children: {[len(g) for g in groups]}"
        )


def _pca_size(block: pd.DataFrame, plan: MedicationContrastPlan) -> int | None:
    """The PCA size for a block wider than it, none for a narrower one."""
    size = plan.n_components
    return size if size is not None and block.shape[1] > size else None


def _contrast_cv(
    plan: MedicationContrastPlan, seed: int, grouped: bool
) -> tuple[CVConfig, CVConfig | None]:
    """Outer and inner CV configs: matched-set grouped when matched, stratified otherwise."""
    if not grouped:
        return CVConfig(strategy="stratified", n_splits=5, shuffle=True, random_state=seed), None
    tuning_splits = int((plan.config.get("tuning") or {}).get("n_splits", 3))
    return (
        CVConfig(strategy="stratified_group_kfold", n_splits=5, shuffle=True, random_state=seed),
        CVConfig(
            strategy="stratified_group_kfold",
            n_splits=tuning_splits,
            shuffle=True,
            random_state=seed,
        ),
    )


def _matched_groups(positive: pd.Index | pd.Series, negative: pd.Series | None) -> pd.Series | None:
    """Matched-set id per child for a contrast, or ``None`` when unmatched."""
    if negative is None:
        return None
    pos = positive if isinstance(positive, pd.Series) else pd.Series(positive, index=positive)
    return pd.concat([pos, negative])


def contrast_scores(
    blocks: dict[str, pd.DataFrame],
    y: pd.Series,
    plan: MedicationContrastPlan,
    *,
    groups: pd.Series | None = None,
) -> pd.Series:
    """Out-of-fold scores of ``y``'s children, late-fused over blocks, mean over repeats."""
    seed = plan.random_state
    runs = []
    for repeat in range(plan.n_repeats):
        cv, tuning_cv = _contrast_cv(plan, seed + repeat, grouped=groups is not None)
        per_block = {}
        for name, block in blocks.items():
            have = y.index.intersection(block.index)
            ys = y.loc[have]
            gs = groups.loc[have] if groups is not None else None
            if ys.nunique() < 2 or ys.value_counts().min() < 5:
                continue
            if gs is not None and safe_group_n_splits(ys, gs, requested=5) < 5:
                continue
            cfg = linear_experiment_config(
                plan.config, _pca_size(block, plan), cv=cv, tuning_cv=tuning_cv
            )
            res = Experiment(cfg).run(
                block.loc[have].to_numpy(dtype=float),
                ys.to_numpy(dtype=int),
                groups=gs.to_numpy() if gs is not None else None,
                sample_ids=have.to_numpy(),
            )
            preds = oof_predictions(res)
            per_block[name] = pd.Series(
                preds["y_proba_1"].to_numpy(), index=preds["SampleID"]
            ).reindex(have)
        runs.append(late_fusion(per_block).reindex(y.index))
    return pd.concat(runs, axis=1).mean(axis=1)


def covariate_block(meta: pd.DataFrame, plan: MedicationContrastPlan) -> pd.DataFrame:
    """The covariates as one-hot columns, the floor every contrast is set against."""
    return pd.get_dummies(meta[plan.covariates].astype(str)).astype(float)


def auc(y: pd.Series, score: pd.Series) -> float:
    """AUC of ``y``'s children that have a score."""
    score = score.reindex(y.index)
    keep = score.notna()
    return float(roc_auc_score(y[keep], score[keep]))


def axis_scores(
    blocks: dict[str, pd.DataFrame],
    y: pd.Series,
    others: pd.Index,
    plan: MedicationContrastPlan,
    *,
    groups: pd.Series | None = None,
) -> pd.Series:
    """Out-of-fold scores of ``y``'s children and, averaged over the folds' models, of the
    ``others`` (never in training), late-fused over blocks."""
    cv, tuning_cv = _contrast_cv(plan, plan.random_state, grouped=groups is not None)
    per_block = {}
    for name, block in blocks.items():
        have = y.index.intersection(block.index)
        ys, extra = y.loc[have], others.intersection(block.index)
        gs = groups.loc[have] if groups is not None else None
        if ys.nunique() < 2 or ys.value_counts().min() < 5:
            continue  # as in contrast_scores: the other blocks score these children
        if gs is not None and safe_group_n_splits(ys, gs, requested=5) < 5:
            continue
        cfg = linear_experiment_config(
            plan.config,
            _pca_size(block, plan),
            cv=cv,
            tuning_cv=tuning_cv,
            return_estimator=True,
        )
        res = Experiment(cfg).run(
            block.loc[have].to_numpy(dtype=float),
            ys.to_numpy(dtype=int),
            groups=gs.to_numpy() if gs is not None else None,
            sample_ids=have.to_numpy(),
        )
        oof = oof_predictions(res).set_index("SampleID")["y_score"]
        if len(extra):
            oof = pd.concat(
                [
                    oof,
                    pd.Series(
                        res.predict(
                            block.loc[extra].to_numpy(dtype=float), method="decision_function"
                        ),
                        index=extra,
                    ),
                ]
            )
        per_block[name] = oof
    return late_fusion(per_block)


def normalisation_index(score: pd.Series, control, unmedicated, medicated) -> float:
    """Where the medicated children's mean score lies, 0 at the controls', 1 at the
    unmedicated children's."""
    c, u = score.loc[control].mean(), score.loc[unmedicated].mean()
    return float((score.loc[medicated].mean() - c) / (u - c))


def _labels(positive, negative) -> pd.Series:
    return pd.Series(1, index=positive).combine_first(pd.Series(0, index=negative)).astype(int)


def _interval(values) -> dict:
    values = np.asarray(values)
    return {
        "median": float(np.median(values)),
        "95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
    }


def _against_draws(blocks, meta, reference, pool, control, plan, n_jobs):
    """Per draw, controls matched to ``reference`` and a matched draw of ``pool``: AUC of
    ``reference`` and of the drawn ``pool`` children, each vs those controls, and of the
    covariates alone."""
    _check_size(plan, reference, pool, control)
    seed, match, ratio = plan.random_state, plan.match, plan.control_ratio

    def one(draw):
        rng = np.random.default_rng(seed + 1000 + draw)
        ref = meta.loc[reference]
        controls, ctrl_sets, controls_used = matched_draw(
            meta.loc[control], ref, rng, match, ratio=ratio
        )
        chosen, chosen_sets, drawn_used = matched_draw(meta.loc[pool], ref, rng, match)
        y_ref, y_pool = _labels(reference, controls), _labels(chosen, controls)
        g_ref = _matched_groups(reference, ctrl_sets)
        g_pool = _matched_groups(chosen_sets, ctrl_sets)
        floor = {"covariates": covariate_block(meta, plan)}
        return (
            auc(y_ref, contrast_scores(blocks, y_ref, plan, groups=g_ref)),
            auc(y_pool, contrast_scores(blocks, y_pool, plan, groups=g_pool)),
            auc(y_ref, contrast_scores(floor, y_ref, plan, groups=g_ref)),
            controls_used,
            drawn_used,
        )

    rows = Parallel(n_jobs=n_jobs)(delayed(one)(d) for d in range(plan.n_draws))
    draws = np.array([row[:3] for row in rows], dtype=float)
    matched = {"controls": [row[3] for row in rows], "drawn": [row[4] for row in rows]}
    difference = draws[:, 0] - draws[:, 1]
    return {
        "reference_auc": _interval(draws[:, 0]),
        "drawn_auc": _interval(draws[:, 1]),
        "difference": _interval(difference),
        "share_of_draws_reference_higher": float((difference > 0).mean()),
        "covariates_auc": _interval(draws[:, 2]),
        "n_reference": int(len(reference)),
        "n_controls": int(ratio * len(reference)),
        "n_draws": int(len(draws)),
    }, (draws[:, :2], matched)


def _direct(blocks, meta, positive, pool, plan, n_jobs):
    """Matched draws of ``pool`` (label 0) vs ``positive`` (label 1): AUC per draw, and
    of the covariates alone."""
    _check_size(plan, positive, pool)

    def one(draw):
        rng = np.random.default_rng(plan.random_state + 2000 + draw)
        chosen, chosen_sets, used = matched_draw(
            meta.loc[pool], meta.loc[positive], rng, plan.match
        )
        y = pd.Series(1, index=positive).combine_first(pd.Series(0, index=chosen)).astype(int)
        g = _matched_groups(positive, chosen_sets)
        return (
            auc(y, contrast_scores(blocks, y, plan, groups=g)),
            auc(y, contrast_scores({"covariates": covariate_block(meta, plan)}, y, plan, groups=g)),
            used,
        )

    rows = Parallel(n_jobs=n_jobs)(delayed(one)(d) for d in range(plan.n_draws))
    draws = np.array([row[:2] for row in rows], dtype=float)
    matched = {"": [row[2] for row in rows]}
    return {
        "auc_median": float(np.median(draws[:, 0])),
        "auc_95": [float(np.quantile(draws[:, 0], 0.025)), float(np.quantile(draws[:, 0], 0.975))],
        "share_of_draws_above_chance": float((draws[:, 0] > 0.5).mean()),
        "covariates_auc_median": float(np.median(draws[:, 1])),
        "n_positive": int(len(positive)),
        "n_draws": int(len(draws)),
    }, (draws[:, 0], matched)


def _axis(blocks, meta, unmedicated, medicated, control, plan, n_jobs):
    """Normalisation index of matched draws of medicated children on the axis of
    unmedicated ADHD vs matched controls."""
    _check_size(plan, unmedicated, medicated, control)

    def axis(draw):
        rng = np.random.default_rng(plan.random_state + 3000 + draw)
        ref = meta.loc[unmedicated]
        controls, ctrl_sets, controls_used = matched_draw(
            meta.loc[control], ref, rng, plan.match, plan.control_ratio
        )
        chosen, _, drawn_used = matched_draw(meta.loc[medicated], ref, rng, plan.match)
        g = _matched_groups(unmedicated, ctrl_sets)
        score = axis_scores(blocks, _labels(unmedicated, controls), chosen, plan, groups=g)
        return (
            normalisation_index(score, controls, unmedicated, chosen),
            auc(_labels(unmedicated, controls), score),
            auc(_labels(chosen, controls), score),
            controls_used,
            drawn_used,
        )

    rows = Parallel(n_jobs=n_jobs)(delayed(axis)(d) for d in range(plan.n_draws))
    axes = np.array([row[:3] for row in rows], dtype=float)
    matched = {"controls": [row[3] for row in rows], "drawn": [row[4] for row in rows]}
    return {
        "normalisation_index": _interval(axes[:, 0]),
        "unmedicated_vs_control_auc": _interval(axes[:, 1]),
        "medicated_vs_control_auc": _interval(axes[:, 2]),
    }, (axes[:, 0], matched)


def _transfer(blocks, meta, unmedicated, medicated, control, plan, n_jobs):
    """ADHD index of the unmedicated children on the axis of medicated ADHD vs controls,
    both drawn with the unmedicated children's make-up and at ``control_ratio`` times their
    size, so the classifier is trained on balanced groups."""
    _check_size(plan, unmedicated, medicated, control)

    def transfer(draw):
        rng = np.random.default_rng(plan.random_state + 4000 + draw)
        ref = meta.loc[unmedicated]
        controls, ctrl_sets, controls_used = matched_draw(
            meta.loc[control], ref, rng, plan.match, plan.control_ratio
        )
        chosen, chosen_sets, drawn_used = matched_draw(
            meta.loc[medicated], ref, rng, plan.match, plan.control_ratio
        )
        g = _matched_groups(chosen_sets, ctrl_sets)
        score = axis_scores(blocks, _labels(chosen, controls), unmedicated, plan, groups=g)
        return (
            normalisation_index(score, controls, chosen, unmedicated),
            auc(_labels(chosen, controls), score),
            auc(_labels(unmedicated, controls), score),
            controls_used,
            drawn_used,
        )

    rows = Parallel(n_jobs=n_jobs)(delayed(transfer)(d) for d in range(plan.n_draws))
    values = np.array([row[:3] for row in rows], dtype=float)
    matched = {"controls": [row[3] for row in rows], "drawn": [row[4] for row in rows]}
    return {
        "adhd_index": _interval(values[:, 0]),
        "medicated_vs_control_auc": _interval(values[:, 1]),
        "unmedicated_vs_control_auc": _interval(values[:, 2]),
    }, (values[:, 0], matched)


def _drug_transfer(blocks, meta, reference, other, control, plan, n_jobs, names):
    """Each drug's classifier (vs controls) scoring the other drug's children, all drawn with
    the reference drug's children's make-up."""
    _check_size(plan, reference, other, control)
    ref_name, other_name = names

    def transfer(draw):
        rng = np.random.default_rng(plan.random_state + 5000 + draw)
        ref = meta.loc[reference]
        controls, ctrl_sets, controls_used = matched_draw(
            meta.loc[control], ref, rng, plan.match, plan.control_ratio
        )
        chosen, chosen_sets, drawn_used = matched_draw(meta.loc[other], ref, rng, plan.match)
        on_ref = axis_scores(
            blocks,
            _labels(reference, controls),
            chosen,
            plan,
            groups=_matched_groups(reference, ctrl_sets),
        )
        on_other = axis_scores(
            blocks,
            _labels(chosen, controls),
            reference,
            plan,
            groups=_matched_groups(chosen_sets, ctrl_sets),
        )
        return (
            normalisation_index(on_ref, controls, reference, chosen),
            normalisation_index(on_other, controls, chosen, reference),
            auc(_labels(reference, controls), on_ref),
            auc(_labels(chosen, controls), on_other),
            controls_used,
            drawn_used,
        )

    rows = Parallel(n_jobs=n_jobs)(delayed(transfer)(d) for d in range(plan.n_draws))
    values = np.array([row[:4] for row in rows], dtype=float)
    matched = {"controls": [row[4] for row in rows], "drawn": [row[5] for row in rows]}
    return {
        f"{other_name}_on_{ref_name}_axis_index": _interval(values[:, 0]),
        f"{ref_name}_on_{other_name}_axis_index": _interval(values[:, 1]),
        f"{ref_name}_vs_control_auc": _interval(values[:, 2]),
        f"{other_name}_vs_control_auc": _interval(values[:, 3]),
    }, (values[:, :2], matched)


def contrasts(
    blocks: dict[str, pd.DataFrame],
    meta: pd.DataFrame,
    plan: MedicationContrastPlan,
    n_jobs: int = 1,
) -> tuple[dict, pd.DataFrame]:
    """Every contrast, its draws matched on ``plan.match`` (none: random draws)."""
    members = child_groups(meta, plan)
    control, unmedicated, medicated = (members[g] for g in ("control", "unmedicated", "medicated"))
    ref_name, other_name = plan.drugs  # the reference drug is the smaller group
    ref, other = members[ref_name], members[other_name]
    logger.info(
        "%d controls, %d unmedicated, %d medicated (%d %s, %d %s)",
        len(control),
        len(unmedicated),
        len(medicated),
        len(ref),
        ref_name,
        len(other),
        other_name,
    )
    summary, draws, all_matched = {}, {}, []

    def attempt(name, columns, fn, *fn_args):
        try:
            summary[name], (values, matched) = fn(*fn_args)
        except (ValueError, RuntimeError) as error:  # too small a group, a failed fit
            logger.warning("%s skipped: %s", name, error)
            summary[name] = {"skipped": str(error)}
            return
        values = np.asarray(values).reshape(len(values), -1)
        for column, value in zip(columns, values.T, strict=True):
            draws[column] = value
        shares = {}
        for role, used in matched.items():
            keys = [",".join(cols) or "none" for cols in used]
            shares[role] = pd.Series(keys, dtype=object).value_counts(normalize=True).to_dict()
            draws[f"{name}_{role}_matched_on" if role else f"{name}_matched_on"] = keys
            all_matched.extend(keys)
        summary[name]["realised_match_shares"] = shares.get("", shares)

    attempt(
        "unmedicated_vs_control",
        ["unmedicated_vs_control", "medicated_vs_control"],
        _against_draws,
        blocks,
        meta,
        unmedicated,
        medicated,
        control,
        plan,
        n_jobs,
    )
    attempt(
        f"{ref_name}_vs_control",
        [f"{ref_name}_vs_control", f"{other_name}_vs_control"],
        _against_draws,
        blocks,
        meta,
        ref,
        other,
        control,
        plan,
        n_jobs,
    )
    attempt(
        "medicated_vs_unmedicated",
        ["medicated_vs_unmedicated"],
        _direct,
        blocks,
        meta,
        unmedicated,
        medicated,
        plan,
        n_jobs,
    )
    attempt(
        f"{other_name}_vs_{ref_name}",
        [f"{other_name}_vs_{ref_name}"],
        _direct,
        blocks,
        meta,
        ref,
        other,
        plan,
        n_jobs,
    )
    attempt(
        "axis",
        ["normalisation_index"],
        _axis,
        blocks,
        meta,
        unmedicated,
        medicated,
        control,
        plan,
        n_jobs,
    )
    attempt(
        "transfer",
        ["adhd_index"],
        _transfer,
        blocks,
        meta,
        unmedicated,
        medicated,
        control,
        plan,
        n_jobs,
    )
    attempt(
        "drug_transfer",
        [f"{other_name}_on_{ref_name}_axis", f"{ref_name}_on_{other_name}_axis"],
        _drug_transfer,
        blocks,
        meta,
        ref,
        other,
        control,
        plan,
        n_jobs,
        (ref_name, other_name),
    )
    summary["matched_on"] = list(plan.match)
    summary["realised_match_shares"] = (
        pd.Series(all_matched, dtype=object).value_counts(normalize=True).to_dict()
    )
    summary["n_children"] = {name: len(index) for name, index in members.items()}
    return summary, pd.DataFrame(draws)


def load_children(
    config: Mapping[str, Any], plan: MedicationContrastPlan
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Mean embedding per child, model and condition, and each child's group and covariate
    columns."""
    columns = list(
        dict.fromkeys(
            [
                *(c for filters in plan.groups.values() for c in filters),
                *(c for filters in plan.drugs.values() for c in filters),
                *plan.covariates,
            ]
        )
    )
    blocks, rows = {}, []
    for model in plan.embedding_models:
        scope_config = {**config, **config["embeddings"], "embedding_model_key": model}
        for condition in plan.conditions:
            container, meta, _ = load_condition_scope(scope_config, condition, plan.target)
            child = meta["group_id"].astype(str).to_numpy()
            X = np.asarray(container.X, dtype=np.float32).reshape(len(child), -1)
            blocks[f"{model}_{condition.split('_')[0]}"] = (
                pd.DataFrame(X, index=child).groupby(level=0).mean()
            )
            rows.append(
                pd.DataFrame(
                    {c: np.asarray(container.coords[c]).astype(str) for c in columns}, index=child
                )
            )
    meta = pd.concat(rows)
    return blocks, meta[~meta.index.duplicated()]


def run(config: dict[str, Any]) -> Path:
    config = widen_group_filters({"session_col": "session", "n_jobs": 1, **config})
    plan = build_medication_contrast_plan(config)
    _, derivative_root, *_ = resolve_decoding_paths(config, input_mode="medication_contrast")
    derivative_root.mkdir(parents=True, exist_ok=True)
    # the cohort as run: its ADHD group widened to every ADHD child
    (derivative_root / "config_used.yaml").write_text(
        yaml.safe_dump(redact_sensitive(config), sort_keys=False)
    )
    blocks, meta = load_children(config, plan)
    summary, draws = contrasts(blocks, meta, plan, n_jobs=int(config["n_jobs"]))
    draws.to_csv(derivative_root / "draws.csv", index=False)
    (derivative_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_run_status(derivative_root, "SUCCESS")
    logger.info("Medication contrasts written to %s", derivative_root)
    return derivative_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cohort_config", required=True, help="Cohort config (configs/cohorts/).")
    parser.add_argument(
        "--analysis_config",
        required=True,
        help="Analysis config (configs/analyses/decoding/medication_contrast.yaml).",
    )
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
    parser.add_argument("--derivative_root", default=None, help="Decoding output root.")
    parser.add_argument("--n_draws", type=int, default=None)
    parser.add_argument("--n_jobs", type=int, default=None)
    parser.add_argument(
        "--match",
        default=None,
        help="Covariates the draws are matched on, comma-separated from the config's "
        "covariates, or 'none' for random draws (default: the config's match).",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    match = None if args.match is None else [] if args.match == "none" else args.match.split(",")
    run(
        resolve_cli_config(
            cohort_config=args.cohort_config,
            analysis_config=args.analysis_config,
            bids_root=args.bids_root,
            metadata=args.metadata,
            desc=args.desc,
            target=args.target,
            embedding_derivative_root=args.embedding_derivative_root,
            embedding_models=args.embedding_models,
            derivative_root=args.derivative_root,
            n_draws=args.n_draws,
            n_jobs=args.n_jobs,
            match=match,
        )
    )


if __name__ == "__main__":
    main()
