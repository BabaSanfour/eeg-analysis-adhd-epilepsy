#!/usr/bin/env python3
"""Does stimulant medication bring ADHD children's EEG towards that of controls?

Children (one first recording each) are controls, unmedicated ADHD or medicated ADHD, and
the medicated ones take one of two drugs (``groups`` and ``drugs`` of the analysis config,
written like a cohort's group filters). Each child is described by its mean frozen
foundation-model embedding per condition (EO, EC) and, when ``descriptor_table_path`` is
given, its QC'd recording descriptors. Every contrast is decoded the same way: the config's
logistic regression per model and condition (fold-local scaling, PCA, via
:class:`coco_pipe.decoding.Experiment`), rank-averaged over those that the child has, out of
fold over repeated 5-fold splits (grouped by matched set when matched, stratified otherwise).
Each contrast is reported for the combined embeddings and separately per source (each
embedding model and descriptors) on the exact same draws.

Groups of different size or make-up are never compared directly. Where a contrast is
set against a smaller group (``reference``), each of many draws takes controls with the
reference's make-up in every cell of the ``match`` covariates, ``control_ratio`` times its
size, and the larger ADHD group at the reference's size and make-up; the reference and the
drawn group are each set against the same drawn controls, so they differ only in medication
and the covariates carry nothing. Each contrast also gets the AUC of all the ``covariates``
alone, its floor, and records the realised covariates matched on in every draw.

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
from collections.abc import Callable, Collection, Mapping, Sequence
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
from coco_pipe.io import read_json, read_table
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from eeg_adhd_epilepsy.analysis.dataset import matched_draw, rows_matching
from eeg_adhd_epilepsy.analysis.utils.common import apply_unit_qc
from eeg_adhd_epilepsy.analysis.utils.decoding import (
    MedicationContrastPlan,
    build_medication_contrast_plan,
    linear_experiment_config,
    load_condition_scope,
    oof_predictions,
    resolve_decoding_paths,
    two_label_children,
)
from eeg_adhd_epilepsy.analysis.utils.ensemble import late_fusion
from eeg_adhd_epilepsy.utils.config import resolve_cli_config

logger = logging.getLogger(__name__)

Scorer = Callable[
    [pd.Series, pd.Series | None, pd.Index | None, tuple[int, str, str]],
    tuple[pd.Series, pd.Series | None],
]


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


def _source_blocks(blocks: Mapping[str, pd.DataFrame]) -> dict[str, dict[str, pd.DataFrame]]:
    """Partition ``blocks`` by source (block key without its trailing condition suffix)."""
    by_source: dict[str, dict[str, pd.DataFrame]] = {}
    for name, block in blocks.items():
        by_source.setdefault(name.rsplit("_", 1)[0], {})[name] = block
    return by_source


def _block_groups(blocks: Mapping[str, pd.DataFrame]) -> dict[str, list[str]]:
    """Block keys per source, with ``""`` for the combined embedding blocks."""
    by_source = _source_blocks(blocks)
    emb = [name for source, grp in by_source.items() if source != "descriptors" for name in grp]
    return {"": emb, **{source: list(grp) for source, grp in by_source.items()}}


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


def _fuse(per_block: dict[str, pd.Series], names: Sequence[str], index: pd.Index) -> pd.Series:
    sub = {name: per_block[name] for name in names if name in per_block}
    if not sub:
        return pd.Series(np.nan, index=index, dtype=float)
    return late_fusion(sub).reindex(index)


def _resolve_block_groups(
    blocks: Mapping[str, pd.DataFrame], plan: MedicationContrastPlan
) -> dict[str, list[str]]:
    """Block keys per source when blocks are given, else the plan's condition names."""
    if blocks:
        return _block_groups(blocks)
    return {"": [c.split("_")[0] for c in plan.conditions]}


def _linear_scorer(
    blocks: Mapping[str, pd.DataFrame], plan: MedicationContrastPlan, seed: int
) -> Scorer:
    """Default logistic-regression scorer for one block (``key = (draw, fit, block)``)."""

    def score(
        y: pd.Series,
        groups: pd.Series | None,
        outside: pd.Index | None,
        key: tuple[int, str, str],
    ) -> tuple[pd.Series, pd.Series | None]:
        block = blocks[key[2]]
        have = y.index.intersection(block.index)
        ys = y.loc[have]
        gs = groups.loc[have] if groups is not None else None
        if ys.nunique() < 2 or ys.value_counts().min() < 5:
            return pd.Series(dtype=float), None
        if gs is not None and safe_group_n_splits(ys, gs, requested=5) < 5:
            return pd.Series(dtype=float), None
        cv, tuning_cv = _contrast_cv(plan, seed, grouped=groups is not None)
        cfg = linear_experiment_config(
            plan.config,
            _pca_size(block, plan),
            cv=cv,
            tuning_cv=tuning_cv,
            return_estimator=outside is not None,
        )
        res = Experiment(cfg).run(
            block.loc[have].to_numpy(dtype=float),
            ys.to_numpy(dtype=int),
            groups=gs.to_numpy() if gs is not None else None,
            sample_ids=have.to_numpy(),
        )
        preds = oof_predictions(res)
        if outside is None:
            oof = pd.Series(preds["y_proba_1"].to_numpy(), index=preds["SampleID"]).reindex(have)
            return oof, None
        oof = preds.set_index("SampleID")["y_score"]
        extra_idx = outside.intersection(block.index)
        extra = (
            pd.Series(
                res.predict(block.loc[extra_idx].to_numpy(dtype=float), method="decision_function"),
                index=extra_idx,
            )
            if len(extra_idx)
            else None
        )
        return oof, extra

    return score


def _score_once(
    scorer: Scorer,
    y: pd.Series,
    groups: pd.Series | None,
    outside: pd.Index | None,
    draw: int,
    fit: str,
    block_groups: Mapping[str, Sequence[str]],
) -> dict[str, pd.Series]:
    block_names = list(dict.fromkeys(name for names in block_groups.values() for name in names))
    per_block: dict[str, pd.Series] = {}
    for name in block_names:
        oof, extra = scorer(y, groups, outside, (draw, fit, name))
        if oof is None or oof.empty:
            continue
        per_block[name] = (
            pd.concat([oof, extra])
            if outside is not None and extra is not None and not extra.empty
            else oof
        )
    full_index = y.index if outside is None else y.index.union(outside)
    return {key: _fuse(per_block, names, full_index) for key, names in block_groups.items()}


def _score_contrast(
    blocks: Mapping[str, pd.DataFrame],
    y: pd.Series,
    plan: MedicationContrastPlan,
    block_groups: Mapping[str, Sequence[str]],
    *,
    groups: pd.Series | None = None,
    outside: pd.Index | None = None,
    draw: int = 0,
    fit: str = "",
    scorer: Scorer | None = None,
) -> dict[str, pd.Series]:
    """Score one fit across every block group via ``scorer`` or the default linear path."""
    if scorer is not None:
        return _score_once(scorer, y, groups, outside, draw, fit, block_groups)
    if outside is not None:
        return _score_once(
            _linear_scorer(blocks, plan, plan.random_state),
            y,
            groups,
            outside,
            draw,
            fit,
            block_groups,
        )
    runs: dict[str, list[pd.Series]] = {key: [] for key in block_groups}
    for repeat in range(plan.n_repeats):
        scored = _score_once(
            _linear_scorer(blocks, plan, plan.random_state + repeat),
            y,
            groups,
            None,
            draw,
            fit,
            block_groups,
        )
        for key, series in scored.items():
            runs[key].append(series)
    return {key: pd.concat(series, axis=1).mean(axis=1) for key, series in runs.items()}


def contrast_scores(
    blocks: dict[str, pd.DataFrame],
    y: pd.Series,
    plan: MedicationContrastPlan,
    *,
    groups: pd.Series | None = None,
) -> pd.Series:
    """Out-of-fold scores of ``y``'s children, late-fused over blocks, mean over repeats."""
    return _score_contrast(blocks, y, plan, {"": list(blocks)}, groups=groups)[""]


def covariate_block(meta: pd.DataFrame, plan: MedicationContrastPlan) -> pd.DataFrame:
    """The covariates as one-hot columns, the floor every contrast is set against."""
    return pd.get_dummies(meta[plan.covariates].astype(str)).astype(float)


def auc(y: pd.Series, score: pd.Series) -> float:
    """AUC of ``y``'s children that have a score (NaN if fewer than two classes)."""
    score = score.reindex(y.index)
    keep = score.notna()
    if y[keep].nunique() < 2:
        return float("nan")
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
    return _score_contrast(blocks, y, plan, {"": list(blocks)}, groups=groups, outside=others)[""]


def normalisation_index(score: pd.Series, control, unmedicated, medicated) -> float:
    """Where the medicated children's mean score lies, 0 at the controls', 1 at the
    unmedicated children's."""
    c = score.reindex(control).mean()
    u = score.reindex(unmedicated).mean()
    m = score.reindex(medicated).mean()
    if pd.isna(c) or pd.isna(u) or pd.isna(m) or u == c:
        return float("nan")
    return float((m - c) / (u - c))


def _labels(positive, negative) -> pd.Series:
    return pd.Series(1, index=positive).combine_first(pd.Series(0, index=negative)).astype(int)


def _interval(values) -> dict:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {"median": float("nan"), "95": [float("nan"), float("nan")]}
    return {
        "median": float(np.median(finite)),
        "95": [float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))],
    }


def _share(values, threshold: float) -> float:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float((finite > threshold).mean()) if len(finite) else float("nan")


def _match_key(covariates: Sequence[str]) -> str:
    return ",".join(covariates) if covariates else "none"


def _collect_draws(rows, keys, summarize, draw_cols, *, pair: bool = True):
    """Unpack parallel draw rows into top-level summary, per-source summaries, draw arrays,
    and realised match covariates."""
    if pair:
        matched = {
            "controls": [controls for _, (controls, _) in rows],
            "drawn": [drawn for _, (_, drawn) in rows],
        }
        shares = {
            role: pd.Series(used, dtype=object).value_counts(normalize=True).to_dict()
            for role, used in matched.items()
        }
    else:
        used = [m for _, m in rows]
        matched = {"": used}
        shares = pd.Series(used, dtype=object).value_counts(normalize=True).to_dict()
    arrays = {key: np.array([scores[key] for scores, _ in rows], dtype=float) for key in keys}
    summaries = {key: summarize(arrays[key], shares) for key in keys}
    draw_values = {key: arrays[key][:, draw_cols] for key in keys}
    sources = {key: summaries[key] for key in keys if key}
    return summaries[""], (draw_values, sources, matched)


def _against_draws(
    blocks,
    meta,
    reference,
    pool,
    control,
    plan,
    n_jobs,
    *,
    scorer: Scorer | None = None,
    fit_prefix: str = "",
    draws: Sequence[int] | None = None,
):
    """Per draw, controls matched to ``reference`` and a matched draw of ``pool``: AUC of
    ``reference`` and of the drawn ``pool`` children, each vs those controls, and of the
    covariates alone."""
    _check_size(plan, reference, pool, control)
    seed, match, ratio = plan.random_state, plan.match, plan.control_ratio
    block_groups = _resolve_block_groups(blocks, plan)
    ref_fit = f"{fit_prefix}_ref" if fit_prefix else "ref"
    drawn_fit = f"{fit_prefix}_drawn" if fit_prefix else "drawn"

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
        floor_auc = auc(y_ref, contrast_scores(floor, y_ref, plan, groups=g_ref))
        ref_scores = _score_contrast(
            blocks, y_ref, plan, block_groups, groups=g_ref, draw=draw, fit=ref_fit, scorer=scorer
        )
        pool_scores = _score_contrast(
            blocks,
            y_pool,
            plan,
            block_groups,
            groups=g_pool,
            draw=draw,
            fit=drawn_fit,
            scorer=scorer,
        )
        scores = {
            key: (auc(y_ref, ref_scores[key]), auc(y_pool, pool_scores[key]), floor_auc)
            for key in block_groups
        }
        return scores, (_match_key(controls_used), _match_key(drawn_used))

    def summarize(draw_arr, shares):
        difference = draw_arr[:, 0] - draw_arr[:, 1]
        return {
            "reference_auc": _interval(draw_arr[:, 0]),
            "drawn_auc": _interval(draw_arr[:, 1]),
            "difference": _interval(difference),
            "share_of_draws_reference_higher": _share(difference, 0.0),
            "covariates_auc": _interval(draw_arr[:, 2]),
            "n_reference": int(len(reference)),
            "n_controls": int(ratio * len(reference)),
            "n_draws": int(len(draw_arr)),
            "realised_match_shares": shares,
        }

    draw_ids = range(plan.n_draws) if draws is None else draws
    rows = Parallel(n_jobs=n_jobs)(delayed(one)(d) for d in draw_ids)
    return _collect_draws(rows, block_groups, summarize, slice(None, 2))


def _direct(
    blocks,
    meta,
    positive,
    pool,
    plan,
    n_jobs,
    *,
    scorer: Scorer | None = None,
    fit_name: str = "direct",
    draws: Sequence[int] | None = None,
):
    """Matched draws of ``pool`` (label 0) vs ``positive`` (label 1): AUC per draw, and
    of the covariates alone."""
    _check_size(plan, positive, pool)
    block_groups = _resolve_block_groups(blocks, plan)

    def one(draw):
        rng = np.random.default_rng(plan.random_state + 2000 + draw)
        chosen, chosen_sets, used = matched_draw(
            meta.loc[pool], meta.loc[positive], rng, plan.match
        )
        y = _labels(positive, chosen)
        g = _matched_groups(positive, chosen_sets)
        floor = {"covariates": covariate_block(meta, plan)}
        floor_auc = auc(y, contrast_scores(floor, y, plan, groups=g))
        scored = _score_contrast(
            blocks, y, plan, block_groups, groups=g, draw=draw, fit=fit_name, scorer=scorer
        )
        scores = {key: (auc(y, scored[key]), floor_auc) for key in block_groups}
        return scores, _match_key(used)

    def summarize(draw_arr, shares):
        aucs = _interval(draw_arr[:, 0])
        return {
            "auc_median": aucs["median"],
            "auc_95": aucs["95"],
            "share_of_draws_above_chance": _share(draw_arr[:, 0], 0.5),
            "covariates_auc_median": _interval(draw_arr[:, 1])["median"],
            "n_positive": int(len(positive)),
            "n_draws": int(len(draw_arr)),
            "realised_match_shares": shares,
        }

    draw_ids = range(plan.n_draws) if draws is None else draws
    rows = Parallel(n_jobs=n_jobs)(delayed(one)(d) for d in draw_ids)
    return _collect_draws(rows, block_groups, summarize, 0, pair=False)


def _axis(
    blocks,
    meta,
    unmedicated,
    medicated,
    control,
    plan,
    n_jobs,
    *,
    scorer: Scorer | None = None,
    draws: Sequence[int] | None = None,
):
    """Normalisation index of matched draws of medicated children on the axis of
    unmedicated ADHD vs matched controls."""
    _check_size(plan, unmedicated, medicated, control)
    block_groups = _resolve_block_groups(blocks, plan)

    def axis(draw):
        rng = np.random.default_rng(plan.random_state + 3000 + draw)
        ref = meta.loc[unmedicated]
        controls, ctrl_sets, controls_used = matched_draw(
            meta.loc[control], ref, rng, plan.match, plan.control_ratio
        )
        chosen, _, drawn_used = matched_draw(meta.loc[medicated], ref, rng, plan.match)
        y_unmed, y_med = _labels(unmedicated, controls), _labels(chosen, controls)
        g = _matched_groups(unmedicated, ctrl_sets)
        scored = _score_contrast(
            blocks,
            y_unmed,
            plan,
            block_groups,
            groups=g,
            outside=chosen,
            draw=draw,
            fit="axis",
            scorer=scorer,
        )
        scores = {
            key: (
                normalisation_index(scored[key], controls, unmedicated, chosen),
                auc(y_unmed, scored[key]),
                auc(y_med, scored[key]),
            )
            for key in block_groups
        }
        return scores, (_match_key(controls_used), _match_key(drawn_used))

    def summarize(axes, shares):
        return {
            "normalisation_index": _interval(axes[:, 0]),
            "unmedicated_vs_control_auc": _interval(axes[:, 1]),
            "medicated_vs_control_auc": _interval(axes[:, 2]),
            "realised_match_shares": shares,
        }

    draw_ids = range(plan.n_draws) if draws is None else draws
    rows = Parallel(n_jobs=n_jobs)(delayed(axis)(d) for d in draw_ids)
    return _collect_draws(rows, block_groups, summarize, 0)


def _transfer(
    blocks,
    meta,
    unmedicated,
    medicated,
    control,
    plan,
    n_jobs,
    *,
    scorer: Scorer | None = None,
    draws: Sequence[int] | None = None,
):
    """ADHD index of the unmedicated children on the axis of medicated ADHD vs controls,
    both drawn with the unmedicated children's make-up and at ``control_ratio`` times their
    size, so the classifier is trained on balanced groups."""
    _check_size(plan, unmedicated, medicated, control)
    block_groups = _resolve_block_groups(blocks, plan)

    def transfer(draw):
        rng = np.random.default_rng(plan.random_state + 4000 + draw)
        ref = meta.loc[unmedicated]
        controls, ctrl_sets, controls_used = matched_draw(
            meta.loc[control], ref, rng, plan.match, plan.control_ratio
        )
        chosen, chosen_sets, drawn_used = matched_draw(
            meta.loc[medicated], ref, rng, plan.match, plan.control_ratio
        )
        y_med, y_unmed = _labels(chosen, controls), _labels(unmedicated, controls)
        g = _matched_groups(chosen_sets, ctrl_sets)
        scored = _score_contrast(
            blocks,
            y_med,
            plan,
            block_groups,
            groups=g,
            outside=unmedicated,
            draw=draw,
            fit="transfer",
            scorer=scorer,
        )
        scores = {
            key: (
                normalisation_index(scored[key], controls, chosen, unmedicated),
                auc(y_med, scored[key]),
                auc(y_unmed, scored[key]),
            )
            for key in block_groups
        }
        return scores, (_match_key(controls_used), _match_key(drawn_used))

    def summarize(values, shares):
        return {
            "adhd_index": _interval(values[:, 0]),
            "medicated_vs_control_auc": _interval(values[:, 1]),
            "unmedicated_vs_control_auc": _interval(values[:, 2]),
            "realised_match_shares": shares,
        }

    draw_ids = range(plan.n_draws) if draws is None else draws
    rows = Parallel(n_jobs=n_jobs)(delayed(transfer)(d) for d in draw_ids)
    return _collect_draws(rows, block_groups, summarize, 0)


def _drug_transfer(
    blocks,
    meta,
    reference,
    other,
    control,
    plan,
    n_jobs,
    names,
    *,
    scorer: Scorer | None = None,
    draws: Sequence[int] | None = None,
):
    """Each drug's classifier (vs controls) scoring the other drug's children, all drawn with
    the reference drug's children's make-up."""
    _check_size(plan, reference, other, control)
    ref_name, other_name = names
    block_groups = _resolve_block_groups(blocks, plan)

    def transfer(draw):
        rng = np.random.default_rng(plan.random_state + 5000 + draw)
        ref = meta.loc[reference]
        controls, ctrl_sets, controls_used = matched_draw(
            meta.loc[control], ref, rng, plan.match, plan.control_ratio
        )
        chosen, chosen_sets, drawn_used = matched_draw(meta.loc[other], ref, rng, plan.match)
        y_ref, y_other = _labels(reference, controls), _labels(chosen, controls)
        on_ref = _score_contrast(
            blocks,
            y_ref,
            plan,
            block_groups,
            groups=_matched_groups(reference, ctrl_sets),
            outside=chosen,
            draw=draw,
            fit="drug_transfer_ref",
            scorer=scorer,
        )
        on_other = _score_contrast(
            blocks,
            y_other,
            plan,
            block_groups,
            groups=_matched_groups(chosen_sets, ctrl_sets),
            outside=reference,
            draw=draw,
            fit="drug_transfer_other",
            scorer=scorer,
        )
        scores = {
            key: (
                normalisation_index(on_ref[key], controls, reference, chosen),
                normalisation_index(on_other[key], controls, chosen, reference),
                auc(y_ref, on_ref[key]),
                auc(y_other, on_other[key]),
                auc(y_other, on_ref[key]),
                auc(y_ref, on_other[key]),
            )
            for key in block_groups
        }
        return scores, (_match_key(controls_used), _match_key(drawn_used))

    def summarize(values, shares):
        return {
            f"{other_name}_on_{ref_name}_axis_index": _interval(values[:, 0]),
            f"{ref_name}_on_{other_name}_axis_index": _interval(values[:, 1]),
            f"{ref_name}_vs_control_auc": _interval(values[:, 2]),
            f"{other_name}_vs_control_auc": _interval(values[:, 3]),
            f"{ref_name}_model_on_{other_name}_auc": _interval(values[:, 4]),
            f"{other_name}_model_on_{ref_name}_auc": _interval(values[:, 5]),
            "realised_match_shares": shares,
        }

    draw_ids = range(plan.n_draws) if draws is None else draws
    rows = Parallel(n_jobs=n_jobs)(delayed(transfer)(d) for d in draw_ids)
    return _collect_draws(rows, block_groups, summarize, slice(None, 2))


def contrasts(
    blocks: dict[str, pd.DataFrame],
    meta: pd.DataFrame,
    plan: MedicationContrastPlan,
    n_jobs: int = 1,
    *,
    scorer: Scorer | None = None,
    include: Collection[str] | None = None,
    draws: Sequence[int] | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Every contrast, its draws matched on ``plan.match`` (none: random draws)."""
    members = child_groups(meta, plan)
    control, unmedicated, medicated = (members[g] for g in ("control", "unmedicated", "medicated"))
    ref_name, other_name = plan.drugs  # the reference drug is the smaller group
    ref, other = members[ref_name], members[other_name]
    sources = list(_source_blocks(blocks))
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
    summary, draw_cols, all_matched = {}, {}, []
    by_source: dict[str, dict[str, Any]] = {source: {} for source in sources}

    def attempt(name, columns, fn, *fn_args, **fn_kwargs):
        if include is not None and name not in include:
            return
        try:
            summary[name], (draw_values, source_summaries, matched) = fn(
                *fn_args, scorer=scorer, draws=draws, **fn_kwargs
            )
        except (ValueError, RuntimeError) as error:  # too small a group, a failed fit
            logger.warning("%s skipped: %s", name, error)
            skipped = {"skipped": str(error)}
            summary[name] = skipped
            for source in sources:
                by_source[source][name] = dict(skipped)
            return
        for key, raw in draw_values.items():
            values = np.asarray(raw).reshape(len(raw), -1)
            prefix = f"{key}__" if key else ""
            for column, value in zip(columns, values.T, strict=True):
                draw_cols[f"{prefix}{column}"] = value
        for source, src_summary in source_summaries.items():
            by_source[source][name] = src_summary
        for role, used in matched.items():
            column = f"{name}_{role}_matched_on" if role else f"{name}_matched_on"
            draw_cols[column] = used
            all_matched.extend(used)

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
        fit_prefix="unmedicated_vs_control",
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
        fit_prefix=f"{ref_name}_vs_control",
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
        fit_name="medicated_vs_unmedicated",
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
        fit_name=f"{other_name}_vs_{ref_name}",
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
    if sources:
        summary["by_source"] = by_source
        summary["sources"] = sources
    summary["matched_on"] = list(plan.match)
    summary["realised_match_shares"] = (
        pd.Series(all_matched, dtype=object).value_counts(normalize=True).to_dict()
    )
    summary["n_children"] = {name: len(index) for name, index in members.items()}
    return summary, pd.DataFrame(draw_cols)


_FORBIDDEN_MED_FEATURES = frozenset(
    {
        "asm",
        "LEV",
        "LTG",
        "LCS",
        "CLB",
        "CBZ",
        "VPA",
        "ETH",
        "TPM",
        "RUF",
        "BRV",
        "STP",
        "OXZ",
        "CBM",
        "other_asm",
    }
)
_MATCH_TO_SCHEME_ID = {
    "": "none",
    "none": "none",
    "sex": "sex",
    "age_group": "age_group",
    "autism": "autism",
    "age_group,sex": "age_sex",
    "autism,age_group,sex": "autism_age_sex",
    "epilepsy,asm_resistant": "epilepsy_asm",
    "epilepsy,asm_resistant,age_group,sex": "epilepsy_asm_age_sex",
    "epilepsy,asm_resistant,autism,age_group,sex": "all_five",
}


def load_medication_contrast_grid(
    path: Path, *, cohort: str | None = None, variant: str = "base"
) -> dict[str, Any]:
    """Load a multi-scheme medication-contrast grid from JSON, parquet, or run directory."""
    src = Path(path).expanduser()
    if src.is_dir():
        raw_schemes: dict[str, Any] = {}
        for sub_json in sorted(src.rglob("summary.json")):
            obj = read_json(sub_json)
            mkey = ",".join(obj.get("matched_on") or ())
            sid = _MATCH_TO_SCHEME_ID.get(mkey, mkey.replace(",", "_") or "none")
            raw_schemes[sid] = {
                "requested_match": mkey or "none",
                **obj.get("by_source", {}).get("descriptors", obj),
            }
        grid: dict[str, Any] = {"schemes": raw_schemes, "source_file": str(src)}
    elif src.suffix.lower() == ".json":
        grid = dict(read_json(src))
        grid["source_file"] = str(src)
    else:
        df = read_table(src, drop_all_empty=False)
        if cohort is not None:
            df = df.loc[df["cohort"].astype(str) == str(cohort)]
        if "variant" in df.columns:
            df = df.loc[df["variant"].astype(str) == str(variant)]
        raw_schemes = {}
        for _, row in df.iterrows():
            mkey = str(row["matched_on"]).strip()
            sid = _MATCH_TO_SCHEME_ID.get(mkey, mkey.replace(",", "_") or "none")
            desc = row["descriptors"]
            obj = json.loads(desc) if isinstance(desc, str) else dict(desc)
            raw_schemes[sid] = {"requested_match": mkey or "none", **obj}
        grid = {"schemes": raw_schemes, "source_file": str(src)}

    feat_names = grid.get("feature_names")
    if feat_names is not None:
        bad = [
            str(c) for c in feat_names if "_ch-" not in str(c) or str(c) in _FORBIDDEN_MED_FEATURES
        ]
        if bad:
            raise ValueError(f"Non-EEG feature(s) in medication contrast grid: {bad[:10]}.")

    schemes_norm: dict[str, dict[str, Any]] = {}
    for sid, sobj in grid.get("schemes", {}).items():
        entry = dict(sobj)
        if "against_draws" not in entry and "unmedicated_vs_control" in entry:
            entry["against_draws"] = entry["unmedicated_vs_control"]
        req_raw = entry.get("requested_match", sid)
        req_key = (
            ",".join(map(str, req_raw))
            if isinstance(req_raw, list)
            else str(req_raw).replace("+", ",")
        ) or "none"
        if "fully_realised" not in entry:
            fr: dict[str, bool] = {}
            for bkey in ("against_draws", "transfer", "drug_transfer"):
                blk = entry.get(bkey)
                if isinstance(blk, Mapping) and isinstance(
                    blk.get("realised_match_shares"), Mapping
                ):
                    sh = blk["realised_match_shares"]
                    fr[bkey] = (
                        float(sh.get("controls", {}).get(req_key, 0.0)) >= 1.0 - 1e-12
                        and float(sh.get("drawn", {}).get(req_key, 0.0)) >= 1.0 - 1e-12
                    )
            entry["fully_realised"] = fr
        schemes_norm[str(sid)] = entry
    grid["schemes"] = schemes_norm
    return grid


def extract_normalisation_table(
    grid: Mapping[str, Any], schemes: Sequence[Mapping[str, Any]]
) -> pd.DataFrame:
    """Extract fully realised unmedicated-vs-medicated AUC difference rows for Fig 2c & Table S6."""
    src = str(grid.get("source_file", ""))
    rows: list[dict[str, Any]] = []
    for order, spec in enumerate(schemes, start=1):
        sid = str(spec["key"])
        if sid not in grid["schemes"]:
            raise ValueError(f"Missing matching scheme {sid!r} in medication contrast grid.")
        sc = grid["schemes"][sid]
        if not bool(sc.get("fully_realised", {}).get("against_draws", False)):
            raise ValueError(f"Scheme {sid!r} is not fully realised for 'against_draws'.")
        ad = sc["against_draws"]
        ref, drw, diff = ad["reference_auc"], ad["drawn_auc"], ad["difference"]
        share = float(ad["share_of_draws_reference_higher"])
        rows.append(
            {
                "section_order": order,
                "scheme_key": sid,
                "row_label": str(spec["label"]),
                "plot_label": str(spec.get("plot_label", spec["label"])),
                "n_draws": int(ad["n_draws"]),
                "unmed_auc_median": float(ref["median"]),
                "unmed_auc_lo95": float(ref["95"][0]),
                "unmed_auc_hi95": float(ref["95"][1]),
                "med_auc_median": float(drw["median"]),
                "med_auc_lo95": float(drw["95"][0]),
                "med_auc_hi95": float(drw["95"][1]),
                "diff_unmed_minus_med_median": float(diff["median"]),
                "diff_unmed_minus_med_lo95": float(diff["95"][0]),
                "diff_unmed_minus_med_hi95": float(diff["95"][1]),
                "share_unmed_higher": share,
                "share_unmed_higher_pct": share * 100.0,
                "source_file": src,
            }
        )
    return pd.DataFrame(rows)


def extract_transfer_table(
    grid: Mapping[str, Any], *, block: str, schemes: Sequence[Mapping[str, Any]]
) -> pd.DataFrame:
    """Extract fully realised transfer & own-test AUC rows for Fig 2d and Table S7."""
    if block not in ("cross_drug", "med_to_unmed"):
        raise ValueError(f"Unknown transfer block {block!r}; expected 'cross_drug'|'med_to_unmed'.")
    src = str(grid.get("source_file", ""))
    bkey = "drug_transfer" if block == "cross_drug" else "transfer"
    rows: list[dict[str, Any]] = []
    for order, spec in enumerate(schemes, start=1):
        sid = str(spec["key"])
        if sid not in grid["schemes"]:
            raise ValueError(f"Missing matching scheme {sid!r} in medication contrast grid.")
        sc = grid["schemes"][sid]
        if not bool(sc.get("fully_realised", {}).get(bkey, False)):
            raise ValueError(f"Scheme {sid!r} is not fully realised for {bkey!r}.")
        obj = sc[bkey]
        if block == "cross_drug":
            mph_own_k = (
                "methylphenidate_own_auc"
                if "methylphenidate_own_auc" in obj
                else "methylphenidate_vs_control_auc"
            )
            ldx_own_k = (
                "lisdexamfetamine_own_auc"
                if "lisdexamfetamine_own_auc" in obj
                else "lisdexamfetamine_vs_control_auc"
            )
            series_defs = (
                (
                    "mph_on_ldx",
                    "methylphenidate",
                    "transfer",
                    "MPH model on LDX against non-ADHD (transfer)",
                    "methylphenidate_model_on_lisdexamfetamine_auc",
                ),
                (
                    "mph_on_mph",
                    "methylphenidate",
                    "own_test",
                    "MPH model on MPH against non-ADHD (own test)",
                    mph_own_k,
                ),
                (
                    "ldx_on_mph",
                    "lisdexamfetamine",
                    "transfer",
                    "LDX model on MPH against non-ADHD (transfer)",
                    "lisdexamfetamine_model_on_methylphenidate_auc",
                ),
                (
                    "ldx_on_ldx",
                    "lisdexamfetamine",
                    "own_test",
                    "LDX model on LDX against non-ADHD (own test)",
                    ldx_own_k,
                ),
            )
            n_ref = int(obj["n_reference"])
            n_ctrl = int(obj["n_controls"])
            n_drw = int(obj["n_draws"])
        else:
            ag = sc["against_draws"]
            series_defs = (
                (
                    "med_on_unmed",
                    "medicated",
                    "transfer",
                    "Medicated model on unmedicated ADHD against non-ADHD (transfer)",
                    "unmedicated_vs_control_auc",
                ),
                (
                    "med_on_med",
                    "medicated",
                    "own_test",
                    "Medicated model on medicated ADHD against non-ADHD (own test)",
                    "medicated_vs_control_auc",
                ),
            )
            n_ref = int(ag["n_reference"])
            n_ctrl = int(ag["n_controls"])
            n_drw = int(ag["n_draws"])
        for series_id, model_grp, role, slbl, jkey in series_defs:
            if jkey not in obj:
                raise ValueError(f"Missing required key {jkey!r} in {sid}/{bkey}.")
            stat = obj[jkey]
            rows.append(
                {
                    "scheme_order": order,
                    "scheme_key": sid,
                    "row_label": str(spec["label"]),
                    "plot_label": str(spec.get("plot_label", spec["label"])),
                    "series_id": series_id,
                    "series_label": slbl,
                    "model_group": model_grp,
                    "test_role": role,
                    "n_group1_per_draw": n_ref,
                    "n_group2_per_draw": n_ref,
                    "n_non_adhd_per_draw": n_ctrl,
                    "n_draws": n_drw,
                    "auc_median": float(stat["median"]),
                    "auc_95_lo": float(stat["95"][0]),
                    "auc_95_hi": float(stat["95"][1]),
                    "source_file": src,
                }
            )
    return pd.DataFrame(rows)


def load_children(
    config: Mapping[str, Any], plan: MedicationContrastPlan
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Mean embedding per child, model and condition (and optional QC'd descriptors), with
    each child's group and covariate columns."""
    label_columns = list(
        dict.fromkeys(
            [
                *(c for filters in plan.groups.values() for c in filters),
                *(c for filters in plan.drugs.values() for c in filters),
            ]
        )
    )
    columns = list(dict.fromkeys([*label_columns, *plan.covariates]))
    blocks, rows = {}, []

    def record_meta(container, child):
        rows.append(
            pd.DataFrame(
                {c: np.asarray(container.coords[c]).astype(str) for c in columns}, index=child
            )
        )

    for model in plan.embedding_models:
        scope_config = {**config, **config["embeddings"], "embedding_model_key": model}
        for condition in plan.conditions:
            container, meta, _ = load_condition_scope(scope_config, condition, plan.target)
            child = meta["group_id"].astype(str).to_numpy()
            X = np.asarray(container.X, dtype=np.float32).reshape(len(child), -1)
            blocks[f"{model}_{condition.split('_')[0]}"] = (
                pd.DataFrame(X, index=child).groupby(level=0).mean()
            )
            record_meta(container, child)

    if config.get("descriptor_table_path"):
        scope_config = {**config, **config["descriptors"]}
        frames, children, conditions = [], [], []
        for condition in plan.conditions:
            container, meta, _ = load_condition_scope(scope_config, condition, plan.target)
            # the descriptor QC of a flat unit of the classical decoding
            container, keep = apply_unit_qc(container, container, scope_config)
            meta = meta.iloc[keep].reset_index(drop=True)
            child = meta["group_id"].astype(str).to_numpy()
            frames.append(
                pd.DataFrame(
                    np.asarray(container.X, dtype=float), columns=container.coords["feature"]
                )
            )
            children.append(child)
            conditions.append(np.full(len(child), condition))
            record_meta(container, child)
        flat = pd.concat(frames, ignore_index=True)
        # no imputation: a column missing in one condition, or with a NaN, is dropped
        flat = flat.loc[:, flat.notna().all()]
        child_all, cond_all = np.concatenate(children), np.concatenate(conditions)
        for condition in plan.conditions:
            mask = cond_all == condition
            blocks[f"descriptors_{condition.split('_')[0]}"] = (
                flat.loc[mask].set_axis(child_all[mask]).groupby(level=0).mean()
            )

    meta = pd.concat(rows)
    two_labels = two_label_children(
        meta.index, meta[label_columns].itertuples(index=False, name=None)
    )
    if two_labels:
        logger.warning("%d children with two labels left out: %s", len(two_labels), two_labels)
        blocks = {
            name: frame.drop(index=two_labels, errors="ignore") for name, frame in blocks.items()
        }
        meta = meta.drop(index=two_labels)
    deduped = meta[~meta.index.duplicated()].copy()
    deduped.attrs["n_children_two_labels"] = len(two_labels)
    return blocks, deduped


def run(config: dict[str, Any]) -> Path:
    config = widen_group_filters({"session_col": "session", "n_jobs": 1, **config})
    desc_only = bool(config.get("descriptor_table_path") and not config.get("embedding_models"))
    plan = build_medication_contrast_plan(config, require_embedding_models=not desc_only)
    _, derivative_root, *_ = resolve_decoding_paths(config, input_mode="medication_contrast")
    derivative_root.mkdir(parents=True, exist_ok=True)
    # the cohort as run: its ADHD group widened to every ADHD child
    (derivative_root / "config_used.yaml").write_text(
        yaml.safe_dump(redact_sensitive(config), sort_keys=False)
    )
    blocks, meta = load_children(config, plan)
    summary, draws = contrasts(blocks, meta, plan, n_jobs=int(config["n_jobs"]))
    summary["n_children_two_labels"] = int(meta.attrs.get("n_children_two_labels", 0))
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
    parser.add_argument("--embedding_derivative_root", default=None)
    parser.add_argument(
        "--embedding_models",
        nargs="*",
        default=None,
        help=(
            "Override the config's embedding_models list "
            "(empty with --descriptor_table_path for descriptors only)."
        ),
    )
    parser.add_argument(
        "--descriptor_table_path", default=None, help="sensor_recording_features.parquet"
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
            descriptor_table_path=args.descriptor_table_path,
            derivative_root=args.derivative_root,
            n_draws=args.n_draws,
            n_jobs=args.n_jobs,
            match=match,
        )
    )


if __name__ == "__main__":
    main()
