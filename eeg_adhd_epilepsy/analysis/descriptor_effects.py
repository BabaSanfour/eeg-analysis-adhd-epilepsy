#!/usr/bin/env python3
"""Child-level descriptor effect sizes, TBR equivalence, and aperiodic age interaction.

Each analysis operates on a cohort's two groups (the first eval of the cohort config, as in
child-level decoding) and its recording-level descriptor table after classical decoding QC
(column pruning and measure-grouped outlier QC; when ``--matched`` is passed, groups are
matched per condition after QC and two-label removal).

Unit of analysis
----------------
Each child (``patient_group_id``) contributes one value per descriptor and condition
(``EO_baseline``, ``EC_baseline``), computed as the mean over the child's recordings in the
cohort while preserving ``NaN`` when all recordings are ``NaN``. Children observed with two
conflicting group labels across recordings or conditions are left out and listed in
``summary.json``. Every surviving per-sensor descriptor column is analysed together with
one channel mean per descriptor statistic (``sensor="mean"``), averaged over sensors per
child and condition while preserving ``NaN`` if all sensors are ``NaN``.

Missing-value policy
--------------------
Undefined values stay ``NaN`` and are never filled or imputed. A child missing a descriptor
(or missing ``age`` or a non-constant covariate in the interaction regression) is left out
of that descriptor's statistics, and both included and missing counts are reported.

Effect sizes and equivalence (``effects.csv``)
----------------------------------------------
For every descriptor (each sensor and ``sensor="mean"``) and condition:

- **Hedges' g**: positive group minus negative group divided by the pooled standard
  deviation, multiplied by the small-sample correction
  :math:`J = 1 - 3 / (4 (n_1 + n_2 - 2) - 1)`.
- **Bootstrap interval**: percentile interval (default 95%, ``n_resamples=2000``) obtained by
  resampling children with replacement within each group with a fixed random seed.
- **Welch t-test and FDR**: two-sided unequal-variance Welch :math:`t`-test :math:`p`-value
  and Benjamini-Hochberg :math:`q`-value computed within each condition across all
  descriptors, keeping ``NaN`` :math:`p`-values as ``NaN`` without affecting valid rows.
- **Theta/beta ratio (TBR) equivalence**: for TBR (``sensor`` in ``mean``, ``Fz``, ``Cz``)
  per condition, the 90% percentile bootstrap interval (quantiles 0.05 and 0.95 of the same
  bootstrap distribution) is written to ``ci90_low`` and ``ci90_high`` with ``equivalent``
  set to ``True`` iff the interval lies strictly inside ``(-equivalence_bound,
  +equivalence_bound)`` (default ``0.3``). Non-TBR rows leave these three columns empty.

Group x age interaction (``age_interaction.csv``)
-------------------------------------------------
Run only when the cohort spans at least two age groups (skipped for single-age-group
cohorts). For the aperiodic exponent and offset (``sensor="mean"`` and each sensor) per
condition, fits ordinary least squares ``y ~ group + age + group:age + sex`` via
:func:`numpy.linalg.lstsq`, with ``age`` in years centred on the cohort mean. Constant
covariates (such as ``sex`` in single-sex cohorts or in a bootstrap draw) are dropped
before fitting so the design matrix stays full rank. Reports the ``group:age`` slope, its
percentile bootstrap interval (within-group resampling of children), the two-sided
bootstrap :math:`p`-value ``min(1, 2 * min(share <= 0, share >= 0))``, and ``n``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.decoding import write_run_status
from coco_pipe.descriptors import KNOWN_FAMILY_TOKENS
from coco_pipe.descriptors.qc import classify_descriptor_columns
from coco_pipe.io import DataContainer
from coco_pipe.utils import resolve_n_jobs
from joblib import Parallel, delayed
from scipy import stats

from eeg_adhd_epilepsy.analysis.dataset import eligible_rows
from eeg_adhd_epilepsy.analysis.utils.common import apply_unit_qc
from eeg_adhd_epilepsy.analysis.utils.decoding import (
    DescriptorEffectsPlan,
    build_descriptor_effects_plan,
    load_condition_scope,
    resolve_decoding_paths,
)
from eeg_adhd_epilepsy.utils.config import resolve_cli_config

logger = logging.getLogger(__name__)

_MISSING_TEXT = frozenset({"", "nan", "none", "null", "<na>"})
_TBR_MEASURES = frozenset({"agg_ratio_theta_beta", "mean_ratio_theta_beta", "ratio_theta_beta"})
_TBR_SENSORS = frozenset({"mean", "fz", "cz"})
_APERIODIC_MEASURES = frozenset({"mean_exponent", "mean_offset", "exponent", "offset"})

EFFECTS_COLUMNS = [
    "descriptor",
    "family",
    "sensor",
    "condition",
    "n_pos",
    "n_neg",
    "n_missing_pos",
    "n_missing_neg",
    "mean_pos",
    "mean_neg",
    "hedges_g",
    "ci95_low",
    "ci95_high",
    "p_value",
    "q_value",
    "ci90_low",
    "ci90_high",
    "equivalent",
]

AGE_INTERACTION_COLUMNS = [
    "descriptor",
    "family",
    "sensor",
    "condition",
    "n",
    "n_pos",
    "n_neg",
    "n_missing",
    "coef_group_age",
    "ci95_low",
    "ci95_high",
    "p_value",
]


@dataclass(frozen=True)
class DescriptorSpec:
    """Identity of one descriptor column (per-sensor or channel mean)."""

    descriptor: str
    family: str
    sensor: str


@dataclass
class ConditionData:
    """Child-level descriptor matrix and metadata for one condition."""

    condition: str
    X: np.ndarray  # (n_children, n_specs), float64 with NaN preserved
    specs: list[DescriptorSpec]
    meta: pd.DataFrame  # indexed by child ID: y, age, optional age_group, covariates
    dropped_columns: list[dict[str, str]]
    qc_dropped_children: list[str]
    nan_inf_rows: int
    extreme_rows: int


# ---------------------------------------------------------------- helpers


def _is_tbr_equivalence_row(spec: DescriptorSpec) -> bool:
    return (
        spec.family == "band"
        and spec.descriptor in _TBR_MEASURES
        and spec.sensor.casefold() in _TBR_SENSORS
    )


def _is_aperiodic_row(spec: DescriptorSpec) -> bool:
    return spec.family == "param" and spec.descriptor in _APERIODIC_MEASURES


def _add_labels(labels: dict[str, int | None], children: np.ndarray, values: np.ndarray) -> None:
    """Record each child's binary label; children seen with two labels get ``None``."""
    for child, value in zip(children, values, strict=True):
        key = str(child)
        val = int(value)
        if labels.setdefault(key, val) != val:
            labels[key] = None


def _clean_text_series(values: Sequence[Any]) -> pd.Series:
    """Normalize text values, converting empty/sentinel strings to ``NaN``."""
    out = []
    for value in values:
        if pd.isna(value):
            out.append(np.nan)
        else:
            text = str(value).strip()
            out.append(np.nan if text.casefold() in _MISSING_TEXT else text)
    return pd.Series(out, dtype=object)


def _dropped_columns_from_meta(meta: Mapping[str, Any] | None) -> list[dict[str, str]]:
    """Extract QC-dropped descriptor column records from container metadata."""
    if not meta:
        return []
    dropped = meta.get("dropped_feature_columns")
    if dropped is None and meta.get("qc_result") is not None:
        dropped = getattr(meta["qc_result"], "feature_columns_dropped", None)
    if not isinstance(dropped, pd.DataFrame) or dropped.empty:
        return []
    records: list[dict[str, str]] = []
    for row in dropped.to_dict("records"):
        records.append(
            {
                "column": str(row.get("column", "")),
                "reason": str(row.get("drop_reason", "")),
            }
        )
    return records


def _extract_feature_specs(container: DataContainer) -> tuple[list[str], list[str], list[str]]:
    """Return ``(families, sensors, measures)`` aligned with ``container.coords['feature']``."""
    names = [str(v) for v in container.coords["feature"]]
    required = ("feature_family", "feature_channel", "feature_measure")
    if all(key in container.coords for key in required):
        return (
            [str(v) for v in container.coords["feature_family"]],
            [str(v) for v in container.coords["feature_channel"]],
            [str(v) for v in container.coords["feature_measure"]],
        )
    classified = classify_descriptor_columns(names, KNOWN_FAMILY_TOKENS)
    return (
        classified["family"].fillna("unknown").astype(str).tolist(),
        classified["channel"].fillna("").astype(str).tolist(),
        classified["measure"].astype(str).tolist(),
    )


def _aggregate_condition_to_children(
    condition: str,
    container: DataContainer,
    meta: pd.DataFrame,
    labels: Mapping[str, int],
    covariates: Sequence[str],
    *,
    dropped_columns: list[dict[str, str]],
    qc_dropped_children: list[str],
    nan_inf_rows: int,
    extreme_rows: int,
) -> ConditionData:
    """Average recordings per child and append one channel mean per descriptor statistic."""
    child_ids = meta["group_id"].astype(str).to_numpy()
    X_raw = np.asarray(container.X, dtype=np.float64)
    X_raw = np.where(np.isfinite(X_raw), X_raw, np.nan)

    families, sensors, measures = _extract_feature_specs(container)
    rec_df = pd.DataFrame(X_raw, index=pd.Index(child_ids, name="child"))
    # Mean over a child's recordings; stays NaN when all recordings for that child are NaN.
    child_df = rec_df.groupby(level=0, sort=True).mean()
    child_index = child_df.index

    grouped_cols: dict[tuple[str, str], list[int]] = {}
    for idx, (family, measure) in enumerate(zip(families, measures, strict=True)):
        grouped_cols.setdefault((family, measure), []).append(idx)

    specs: list[DescriptorSpec] = []
    columns: list[np.ndarray] = []
    for (family, measure), idxs in grouped_cols.items():
        # Channel mean across sensors per child; stays NaN when all sensors are NaN.
        ch_mean = child_df.iloc[:, idxs].mean(axis=1, skipna=True).to_numpy(dtype=np.float64)
        specs.append(DescriptorSpec(descriptor=measure, family=family, sensor="mean"))
        columns.append(ch_mean)
        for idx in idxs:
            specs.append(DescriptorSpec(descriptor=measure, family=family, sensor=sensors[idx]))
            columns.append(child_df.iloc[:, idx].to_numpy(dtype=np.float64))

    X_child = np.column_stack(columns) if columns else np.empty((len(child_index), 0), dtype=float)

    meta_cols: dict[str, pd.Series] = {
        "y": pd.Series([labels[c] for c in child_index], index=child_index, dtype=int)
    }
    if "age" in container.coords:
        age_rec = pd.Series(
            pd.to_numeric(np.asarray(container.coords["age"]), errors="coerce"),
            index=child_ids,
        )
        meta_cols["age"] = age_rec.groupby(level=0, sort=True).mean().reindex(child_index)
    else:
        meta_cols["age"] = pd.Series(np.nan, index=child_index, dtype=float)

    if "age_group" in container.coords:
        ag_rec = _clean_text_series(np.asarray(container.coords["age_group"]))
        ag_rec.index = child_ids
        meta_cols["age_group"] = ag_rec.groupby(level=0, sort=True).first().reindex(child_index)

    for cov in covariates:
        if cov in container.coords:
            cov_rec = _clean_text_series(np.asarray(container.coords[cov]))
            cov_rec.index = child_ids
            meta_cols[cov] = cov_rec.groupby(level=0, sort=True).first().reindex(child_index)
        else:
            meta_cols[cov] = pd.Series(np.nan, index=child_index, dtype=object)

    child_meta = pd.DataFrame(meta_cols, index=child_index)
    return ConditionData(
        condition=condition,
        X=X_child,
        specs=specs,
        meta=child_meta,
        dropped_columns=dropped_columns,
        qc_dropped_children=qc_dropped_children,
        nan_inf_rows=nan_inf_rows,
        extreme_rows=extreme_rows,
    )


# ---------------------------------------------------------------- loading


def load_inputs(
    config: Mapping[str, Any],
    plan: DescriptorEffectsPlan,
) -> tuple[dict[str, ConditionData], list[str]]:
    """Load each condition's descriptors through the shared loader and aggregate per child.

    Returns ``(data_by_condition, two_label_children)``.
    """
    matched = bool(config.get("matched", False))
    scope_config = {
        **config,
        "input_mode": "descriptors",
        "representation": "recording",
        "matched": False,
    }

    loaded: list[
        tuple[
            str,
            DataContainer,
            pd.DataFrame,
            np.ndarray,
            list[dict[str, str]],
            list[str],
            int,
            int,
        ]
    ] = []
    labels: dict[str, int | None] = {}
    for condition in plan.conditions:
        container, meta, label = load_condition_scope(scope_config, condition, plan.target)
        dropped_columns = _dropped_columns_from_meta(container.meta)
        nan_inf_rows = int((container.meta or {}).get("n_dropped_nan_inf", 0))
        extreme_rows = int((container.meta or {}).get("dropped_extreme_rows", 0))

        pre_qc_children = set(meta["group_id"].astype(str))
        container, keep = apply_unit_qc(container, container, scope_config)
        meta = meta.iloc[keep].reset_index(drop=True)
        label = label[keep]
        post_qc_children = set(meta["group_id"].astype(str))
        qc_dropped_children = sorted(pre_qc_children - post_qc_children)

        _add_labels(labels, meta["group_id"].astype(str).to_numpy(), label)
        loaded.append(
            (
                condition,
                container,
                meta,
                label,
                dropped_columns,
                qc_dropped_children,
                nan_inf_rows,
                extreme_rows,
            )
        )

    two_labels = sorted(child for child, value in labels.items() if value is None)
    clean_labels: dict[str, int] = {
        child: int(value) for child, value in labels.items() if value is not None
    }
    if two_labels:
        logger.warning("%d children with two labels left out: %s", len(two_labels), two_labels)

    two_label_set = set(two_labels)
    data_by_condition: dict[str, ConditionData] = {}
    for (
        condition,
        container,
        meta,
        label,
        dropped_columns,
        qc_dropped_children,
        nan_inf_rows,
        extreme_rows,
    ) in loaded:
        if two_label_set:
            keep_mask = ~meta["group_id"].astype(str).isin(two_label_set).to_numpy()
            keep_idx = np.flatnonzero(keep_mask)
            container = container.isel(obs=keep_idx)
            meta = meta.iloc[keep_idx].reset_index(drop=True)
            label = label[keep_idx]
        if matched:
            rows = eligible_rows(
                container,
                matched=True,
                group_filters=config.get("group_filters"),
                covariates=config.get("match_covariates"),
                pooled=False,
            )
            container = container.isel(obs=rows)
            meta = meta.iloc[rows].reset_index(drop=True)
            label = label[rows]

        data_by_condition[condition] = _aggregate_condition_to_children(
            condition=condition,
            container=container,
            meta=meta,
            labels=clean_labels,
            covariates=plan.covariates,
            dropped_columns=dropped_columns,
            qc_dropped_children=qc_dropped_children,
            nan_inf_rows=nan_inf_rows,
            extreme_rows=extreme_rows,
        )
    return data_by_condition, two_labels


# ---------------------------------------------------------------- effect sizes


def hedges_g(pos: np.ndarray, neg: np.ndarray) -> float:
    """Small-sample-corrected Hedges' g (positive group minus negative group).

    Undefined inputs (fewer than 2 finite values in either group or zero pooled SD) return
    ``NaN``.
    """
    x1 = np.asarray(pos, dtype=np.float64)
    x0 = np.asarray(neg, dtype=np.float64)
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]
    n1, n0 = len(x1), len(x0)
    if n1 < 2 or n0 < 2:
        return float("nan")
    df = n1 + n0 - 2
    v1 = float(np.var(x1, ddof=1))
    v0 = float(np.var(x0, ddof=1))
    sp = float(np.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / df))
    if not np.isfinite(sp) or sp <= 0.0:
        return float("nan")
    j = 1.0 - 3.0 / (4.0 * df - 1.0)
    return float(j * (np.mean(x1) - np.mean(x0)) / sp)


def benjamini_hochberg(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values, leaving ``NaN`` p-values as ``NaN``."""
    p = np.asarray(p_values, dtype=np.float64)
    q = np.full(p.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(p)
    if valid.any():
        q[valid] = stats.false_discovery_control(p[valid], method="bh")
    return q


def _bootstrap_hedges_g_block(
    X1: np.ndarray,
    X0: np.ndarray,
    n_resamples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized observed Hedges' g, bootstrap distribution, and Welch p for complete columns."""
    n1, k = X1.shape
    n0 = X0.shape[0]
    df = n1 + n0 - 2
    j = 1.0 - 3.0 / (4.0 * df - 1.0)

    mean1 = X1.mean(axis=0)
    mean0 = X0.mean(axis=0)
    var1 = X1.var(axis=0, ddof=1)
    var0 = X0.var(axis=0, ddof=1)
    sp = np.sqrt(((n1 - 1) * var1 + (n0 - 1) * var0) / df)
    with np.errstate(divide="ignore", invalid="ignore"):
        g_obs = np.where((sp > 0.0) & np.isfinite(sp), j * (mean1 - mean0) / sp, np.nan)

    p_vals = np.full(k, np.nan, dtype=np.float64)
    nonzero_var = (var1 > 0.0) | (var0 > 0.0)
    if nonzero_var.any():
        _, p_sub = stats.ttest_ind(X1[:, nonzero_var], X0[:, nonzero_var], axis=0, equal_var=False)
        p_vals[nonzero_var] = np.asarray(p_sub, dtype=np.float64)

    Z1 = X1 - mean1
    Z0 = X0 - mean0
    W1 = rng.multinomial(n1, np.full(n1, 1.0 / n1), size=n_resamples).astype(np.float64)
    W0 = rng.multinomial(n0, np.full(n0, 1.0 / n0), size=n_resamples).astype(np.float64)

    mz1 = (W1 @ Z1) / n1
    mz0 = (W0 @ Z0) / n0
    m1_b = mean1 + mz1
    m0_b = mean0 + mz0
    v1_b = np.maximum(((W1 @ (Z1 * Z1)) - n1 * (mz1 * mz1)) / (n1 - 1), 0.0)
    v0_b = np.maximum(((W0 @ (Z0 * Z0)) - n0 * (mz0 * mz0)) / (n0 - 1), 0.0)
    sp_b = np.sqrt(((n1 - 1) * v1_b + (n0 - 1) * v0_b) / df)
    with np.errstate(divide="ignore", invalid="ignore"):
        g_boot = np.where((sp_b > 0.0) & np.isfinite(sp_b), j * (m1_b - m0_b) / sp_b, np.nan)

    return g_obs, g_boot, p_vals


def compute_effects(
    data_by_condition: Mapping[str, ConditionData],
    plan: DescriptorEffectsPlan,
) -> pd.DataFrame:
    """Compute per-descriptor Hedges' g, bootstrap CIs, Welch p, BH q, and TBR equivalence."""
    alpha = 1.0 - plan.ci
    ci_quantiles = [alpha / 2.0, 1.0 - alpha / 2.0]
    bound = plan.equivalence_bound
    base_ss = np.random.SeedSequence(plan.random_state)
    cond_seeds = base_ss.spawn(max(len(data_by_condition), 1))

    frames: list[pd.DataFrame] = []
    for cond_seed, (condition, cdata) in zip(cond_seeds, data_by_condition.items(), strict=False):
        n_specs = len(cdata.specs)
        if n_specs == 0:
            continue
        rng = np.random.default_rng(cond_seed)
        y = cdata.meta["y"].to_numpy(dtype=int)
        X_pos = cdata.X[y == 1]
        X_neg = cdata.X[y == 0]
        total_pos = X_pos.shape[0]
        total_neg = X_neg.shape[0]

        finite_pos = np.isfinite(X_pos)
        finite_neg = np.isfinite(X_neg)
        n_pos = finite_pos.sum(axis=0).astype(int)
        n_neg = finite_neg.sum(axis=0).astype(int)
        n_missing_pos = total_pos - n_pos
        n_missing_neg = total_neg - n_neg

        mean_pos = np.full(n_specs, np.nan, dtype=np.float64)
        mean_neg = np.full(n_specs, np.nan, dtype=np.float64)
        for j in range(n_specs):
            if n_pos[j] > 0:
                mean_pos[j] = float(np.mean(X_pos[finite_pos[:, j], j]))
            if n_neg[j] > 0:
                mean_neg[j] = float(np.mean(X_neg[finite_neg[:, j], j]))

        g_arr = np.full(n_specs, np.nan, dtype=np.float64)
        ci95_low = np.full(n_specs, np.nan, dtype=np.float64)
        ci95_high = np.full(n_specs, np.nan, dtype=np.float64)
        p_arr = np.full(n_specs, np.nan, dtype=np.float64)
        ci90_low = np.full(n_specs, np.nan, dtype=np.float64)
        ci90_high = np.full(n_specs, np.nan, dtype=np.float64)
        equivalent = np.full(n_specs, np.nan, dtype=object)

        # Group columns sharing the exact valid-child masks for fast vectorized bootstrap.
        mask_groups: dict[tuple[bytes, bytes], list[int]] = {}
        for j in range(n_specs):
            if n_pos[j] < 2 or n_neg[j] < 2:
                continue
            key = (finite_pos[:, j].tobytes(), finite_neg[:, j].tobytes())
            mask_groups.setdefault(key, []).append(j)

        for col_idxs in mask_groups.values():
            ref = col_idxs[0]
            block_pos = X_pos[finite_pos[:, ref]][:, col_idxs]
            block_neg = X_neg[finite_neg[:, ref]][:, col_idxs]
            g_obs, g_boot, p_sub = _bootstrap_hedges_g_block(
                block_pos, block_neg, plan.n_resamples, rng
            )
            for local_i, col_j in enumerate(col_idxs):
                g_arr[col_j] = g_obs[local_i]
                p_arr[col_j] = p_sub[local_i]
                if not np.isfinite(g_obs[local_i]):
                    continue
                draws = g_boot[:, local_i]
                draws = draws[np.isfinite(draws)]
                if draws.size == 0:
                    continue
                lo, hi = np.quantile(draws, ci_quantiles)
                ci95_low[col_j] = float(lo)
                ci95_high[col_j] = float(hi)
                if _is_tbr_equivalence_row(cdata.specs[col_j]):
                    lo90, hi90 = np.quantile(draws, [0.05, 0.95])
                    ci90_low[col_j] = float(lo90)
                    ci90_high[col_j] = float(hi90)
                    equivalent[col_j] = bool(lo90 > -bound and hi90 < bound)

        q_arr = benjamini_hochberg(p_arr)
        frames.append(
            pd.DataFrame(
                {
                    "descriptor": [s.descriptor for s in cdata.specs],
                    "family": [s.family for s in cdata.specs],
                    "sensor": [s.sensor for s in cdata.specs],
                    "condition": condition,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "n_missing_pos": n_missing_pos,
                    "n_missing_neg": n_missing_neg,
                    "mean_pos": mean_pos,
                    "mean_neg": mean_neg,
                    "hedges_g": g_arr,
                    "ci95_low": ci95_low,
                    "ci95_high": ci95_high,
                    "p_value": p_arr,
                    "q_value": q_arr,
                    "ci90_low": ci90_low,
                    "ci90_high": ci90_high,
                    "equivalent": equivalent,
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=EFFECTS_COLUMNS)
    return pd.concat(frames, ignore_index=True)[EFFECTS_COLUMNS]


# ---------------------------------------------------------------- age interaction


def spans_multiple_age_groups(
    config: Mapping[str, Any],
    data_by_condition: Mapping[str, ConditionData],
) -> tuple[bool, str | None]:
    """Return whether the cohort spans at least two age groups (and skip reason if not)."""
    if "filter_col" in config or "filter_val" in config:
        filter_cols = list(config.get("filter_col") or [])
        filter_vals = list(config.get("filter_val") or [])
    else:
        filters = config.get("filters") or {}
        filter_cols = list(filters)
        filter_vals = [filters[col] for col in filter_cols]

    for col, vals in zip(filter_cols, filter_vals, strict=False):
        if str(col) == "age_group" and vals is not None:
            unique_cfg = {str(v) for v in vals}
            if len(unique_cfg) < 2:
                return False, f"cohort filter restricts age_group to {sorted(unique_cfg)}"

    seen_age_groups: set[str] = set()
    has_age_group_col = False
    for cdata in data_by_condition.values():
        if "age_group" in cdata.meta.columns:
            has_age_group_col = True
            seen_age_groups.update(cdata.meta["age_group"].dropna().astype(str).tolist())
    if has_age_group_col and len(seen_age_groups) < 2:
        return False, f"loaded children span fewer than two age groups ({sorted(seen_age_groups)})"
    return True, None


def _encode_covariate_columns(
    cov_df: pd.DataFrame | None,
    covariates: Sequence[str],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Build valid-row mask and non-constant numeric/dummy covariate columns."""
    if cov_df is None or not covariates:
        n = 0 if cov_df is None else len(cov_df)
        return np.ones(n, dtype=bool), []

    keep = np.ones(len(cov_df), dtype=bool)
    active: list[str] = []
    for name in covariates:
        if name not in cov_df.columns:
            continue
        series = cov_df[name]
        non_missing = series.dropna()
        if non_missing.nunique() < 2:
            # Constant covariate (e.g., sex in male/female strata): drop cleanly.
            continue
        keep &= series.notna().to_numpy()
        active.append(name)

    cols: list[np.ndarray] = []
    if not keep.any():
        return keep, cols

    sub = cov_df.loc[keep]
    for name in active:
        series = sub[name]
        if series.nunique() < 2:
            continue
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().all():
            vals = numeric.to_numpy(dtype=np.float64)
            cols.append(vals - vals.mean())
        else:
            levels = sorted(series.astype(str).unique())
            text = series.astype(str).to_numpy()
            for level in levels[1:]:
                cols.append((text == level).astype(np.float64))
    return keep, cols


def _lstsq_interaction_coef(A: np.ndarray, y: np.ndarray) -> float:
    """Solve OLS with ``numpy.linalg.lstsq`` and return the ``group:age`` slope (col 3)."""
    if A.shape[1] > 4:
        cov_varying = np.ptp(A[:, 4:], axis=0) > 0.0
        if not cov_varying.all():
            keep_cols = np.concatenate([np.arange(4), 4 + np.flatnonzero(cov_varying)])
            A = A[:, keep_cols]
    if len(y) <= A.shape[1]:
        return float("nan")
    beta, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
    if rank < A.shape[1]:
        return float("nan")
    return float(beta[3])


def fit_group_age_interaction(
    y: np.ndarray,
    group: np.ndarray,
    age: np.ndarray,
    covariates_df: pd.DataFrame | None,
    covariate_names: Sequence[str],
    *,
    cohort_mean_age: float,
    n_resamples: int,
    ci: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Fit ``y ~ group + age + group:age + covariates`` and bootstrap the interaction slope."""
    y_arr = np.asarray(y, dtype=np.float64)
    g_arr = np.asarray(group, dtype=np.float64)
    age_arr = np.asarray(age, dtype=np.float64)
    n_total = len(y_arr)

    base_valid = np.isfinite(y_arr) & np.isfinite(g_arr) & np.isfinite(age_arr)
    cov_sub = covariates_df.iloc[np.flatnonzero(base_valid)] if covariates_df is not None else None
    cov_valid, cov_cols = _encode_covariate_columns(cov_sub, covariate_names)

    valid_idx = np.flatnonzero(base_valid)[cov_valid]
    n = int(len(valid_idx))
    y_v = y_arr[valid_idx]
    g_v = g_arr[valid_idx]
    age_c = age_arr[valid_idx] - cohort_mean_age

    n_pos = int((g_v == 1.0).sum())
    n_neg = int((g_v == 0.0).sum())
    n_missing = int(n_total - n)

    empty_result = {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_missing": n_missing,
        "coef_group_age": float("nan"),
        "ci95_low": float("nan"),
        "ci95_high": float("nan"),
        "p_value": float("nan"),
    }
    if n_pos < 2 or n_neg < 2:
        return empty_result

    A = np.column_stack([np.ones(n, dtype=np.float64), g_v, age_c, g_v * age_c, *cov_cols])
    coef = _lstsq_interaction_coef(A, y_v)
    if not np.isfinite(coef):
        return empty_result

    pos_idx = np.flatnonzero(g_v == 1.0)
    neg_idx = np.flatnonzero(g_v == 0.0)
    b_pos = rng.integers(0, len(pos_idx), size=(n_resamples, len(pos_idx)))
    b_neg = rng.integers(0, len(neg_idx), size=(n_resamples, len(neg_idx)))

    boot = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = np.concatenate([pos_idx[b_pos[b]], neg_idx[b_neg[b]]])
        boot[b] = _lstsq_interaction_coef(A[idx], y_v[idx])

    valid_boot = boot[np.isfinite(boot)]
    if valid_boot.size == 0:
        return {**empty_result, "coef_group_age": coef}

    alpha = 1.0 - ci
    lo, hi = np.quantile(valid_boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    share_le = float(np.mean(valid_boot <= 0.0))
    share_ge = float(np.mean(valid_boot >= 0.0))
    p_value = float(min(1.0, 2.0 * min(share_le, share_ge)))
    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_missing": n_missing,
        "coef_group_age": coef,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_value": p_value,
    }


def _cohort_mean_age(data_by_condition: Mapping[str, ConditionData]) -> float:
    """Mean age in years across unique children in the cohort (ignoring ``NaN``)."""
    ages = pd.concat([cdata.meta["age"] for cdata in data_by_condition.values()])
    ages = ages.groupby(level=0).mean().dropna()
    return float(ages.mean()) if not ages.empty else float("nan")


def compute_age_interactions(
    data_by_condition: Mapping[str, ConditionData],
    plan: DescriptorEffectsPlan,
    *,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Fit ``group x age`` interactions for aperiodic exponent and offset per condition."""
    mean_age = _cohort_mean_age(data_by_condition)
    tasks: list[tuple[str, DescriptorSpec, int]] = []
    for condition, cdata in data_by_condition.items():
        for col_idx, spec in enumerate(cdata.specs):
            if _is_aperiodic_row(spec):
                tasks.append((condition, spec, col_idx))

    if not tasks:
        return pd.DataFrame(columns=AGE_INTERACTION_COLUMNS)

    # Spawn a distinct child SeedSequence per task so output is invariant to n_jobs.
    root_ss = np.random.SeedSequence([plan.random_state, 1])
    task_seeds = root_ss.spawn(len(tasks))

    def _run_one(
        condition: str, spec: DescriptorSpec, col_idx: int, seed: np.random.SeedSequence
    ) -> dict[str, Any]:
        cdata = data_by_condition[condition]
        res = fit_group_age_interaction(
            y=cdata.X[:, col_idx],
            group=cdata.meta["y"].to_numpy(dtype=float),
            age=cdata.meta["age"].to_numpy(dtype=float),
            covariates_df=cdata.meta[plan.covariates] if plan.covariates else None,
            covariate_names=plan.covariates,
            cohort_mean_age=mean_age,
            n_resamples=plan.n_resamples,
            ci=plan.ci,
            rng=np.random.default_rng(seed),
        )
        return {
            "descriptor": spec.descriptor,
            "family": spec.family,
            "sensor": spec.sensor,
            "condition": condition,
            **res,
        }

    workers = resolve_n_jobs(n_jobs)
    if workers == 1 or len(tasks) <= 1:
        rows = [
            _run_one(cond, spec, col_idx, seed)
            for (cond, spec, col_idx), seed in zip(tasks, task_seeds, strict=True)
        ]
    else:
        rows = Parallel(n_jobs=workers)(
            delayed(_run_one)(cond, spec, col_idx, seed)
            for (cond, spec, col_idx), seed in zip(tasks, task_seeds, strict=True)
        )
    return pd.DataFrame(rows, columns=AGE_INTERACTION_COLUMNS)


# ---------------------------------------------------------------- summary & run


def _clean_json_value(value: Any) -> Any:
    """Convert NumPy scalars and NaN floats into valid JSON primitives."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else float(value)
    if pd.isna(value):
        return None
    return value


def _frame_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(k): _clean_json_value(v) for k, v in row.items()} for row in df.to_dict("records")]


def build_summary(
    config: Mapping[str, Any],
    plan: DescriptorEffectsPlan,
    data_by_condition: Mapping[str, ConditionData],
    two_labels: list[str],
    effects_df: pd.DataFrame,
    age_df: pd.DataFrame | None,
    age_skip_reason: str | None,
) -> dict[str, Any]:
    """Assemble ``summary.json`` with counts, exclusions, dropped columns, and headline rows."""
    all_labels = pd.concat([cdata.meta["y"] for cdata in data_by_condition.values()])
    all_labels = all_labels[~all_labels.index.duplicated()]

    tbr_mask = (
        effects_df.apply(
            lambda r: _is_tbr_equivalence_row(
                DescriptorSpec(str(r["descriptor"]), str(r["family"]), str(r["sensor"]))
            ),
            axis=1,
        )
        if not effects_df.empty
        else pd.Series(dtype=bool, index=effects_df.index)
    )
    aperiodic_mean_mask = (
        effects_df.apply(
            lambda r: (
                r["sensor"] == "mean"
                and _is_aperiodic_row(
                    DescriptorSpec(str(r["descriptor"]), str(r["family"]), str(r["sensor"]))
                )
            ),
            axis=1,
        )
        if not effects_df.empty
        else pd.Series(dtype=bool, index=effects_df.index)
    )
    age_mean_df = (
        age_df[age_df["sensor"] == "mean"]
        if age_df is not None and not age_df.empty
        else pd.DataFrame(columns=AGE_INTERACTION_COLUMNS)
    )

    return {
        "dataset_name": str(config["dataset_name"]),
        "target": str(plan.target["name"]),
        "matched": bool(config.get("matched", False)),
        "conditions": list(data_by_condition),
        "n_children": {
            "total": {
                "pos": int((all_labels == 1).sum()),
                "neg": int((all_labels == 0).sum()),
            },
            "by_condition": {
                cond: {
                    "pos": int((cdata.meta["y"] == 1).sum()),
                    "neg": int((cdata.meta["y"] == 0).sum()),
                }
                for cond, cdata in data_by_condition.items()
            },
        },
        "children_left_out": {
            "two_labels": list(two_labels),
            "qc_outlier": {
                cond: list(cdata.qc_dropped_children) for cond, cdata in data_by_condition.items()
            },
            "nan_or_extreme_rows": {
                cond: {
                    "nan_inf_rows": cdata.nan_inf_rows,
                    "extreme_rows": cdata.extreme_rows,
                }
                for cond, cdata in data_by_condition.items()
            },
        },
        "columns_dropped_by_qc": {
            cond: list(cdata.dropped_columns) for cond, cdata in data_by_condition.items()
        },
        "age_interaction_run": age_df is not None,
        "age_interaction_skipped_reason": age_skip_reason,
        "tbr_effects": _frame_to_records(effects_df.loc[tbr_mask]),
        "aperiodic_channel_mean_effects": _frame_to_records(effects_df.loc[aperiodic_mean_mask]),
        "aperiodic_channel_mean_age_interaction": _frame_to_records(age_mean_df),
    }


def run(config: dict[str, Any]) -> Path:
    """Run descriptor effect sizes, TBR equivalence, and aperiodic group x age tests."""
    config = {
        "session_col": "session",
        "n_jobs": -1,
        **config,
    }
    plan = build_descriptor_effects_plan(config)
    _, derivative_root, *_ = resolve_decoding_paths(config, input_mode="descriptor_effects")
    derivative_root.mkdir(parents=True, exist_ok=True)

    data_by_condition, two_labels = load_inputs(config, plan)
    effects_df = compute_effects(data_by_condition, plan)
    effects_df.to_csv(derivative_root / "effects.csv", index=False)

    run_age, age_skip_reason = spans_multiple_age_groups(config, data_by_condition)
    age_df: pd.DataFrame | None = None
    if run_age:
        age_df = compute_age_interactions(
            data_by_condition, plan, n_jobs=int(config.get("n_jobs", 1))
        )
        age_df.to_csv(derivative_root / "age_interaction.csv", index=False)
    else:
        logger.info("Skipping age_interaction.csv: %s", age_skip_reason)

    summary = build_summary(
        config,
        plan,
        data_by_condition,
        two_labels,
        effects_df,
        age_df,
        age_skip_reason,
    )
    (derivative_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_run_status(derivative_root, "SUCCESS")
    logger.info("Descriptor effects written to %s", derivative_root)
    return derivative_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cohort_config", required=True, help="Cohort config (configs/cohorts/).")
    parser.add_argument(
        "--analysis_config",
        required=True,
        help="Analysis config (configs/analyses/descriptor_effects.yaml).",
    )
    parser.add_argument("--matched", action="store_true", help="Match the cohort's groups.")
    parser.add_argument("--bids_root", default=None)
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--desc", default="base", choices=["base", "baserejected"])
    parser.add_argument("--target", default=None, help="Override the config's target eval.")
    parser.add_argument(
        "--descriptor_table_path", default=None, help="sensor_recording_features.parquet"
    )
    parser.add_argument("--derivative_root", default=None, help="Decoding output root.")
    parser.add_argument("--n_jobs", type=int, default=None)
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
            descriptor_table_path=args.descriptor_table_path,
            derivative_root=args.derivative_root,
            n_jobs=args.n_jobs,
        )
    )


if __name__ == "__main__":
    main()
