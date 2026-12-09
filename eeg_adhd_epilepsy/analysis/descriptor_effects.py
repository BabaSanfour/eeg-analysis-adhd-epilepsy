#!/usr/bin/env python3
"""Child-level descriptor effect sizes, TBR equivalence, and aperiodic group x age interaction.

Compares a cohort's two groups (the first eval of the cohort config, matching classical
decoding's flat unit per condition: ``load_condition_scope`` -> ``apply_unit_qc`` ->
``eligible_rows(matched=..., pooled=False)``). Multiple runs of a child within a condition are
averaged per descriptor (``NaN`` preserved) after checking child-level metadata consistency;
every surviving per-sensor column is analysed with one channel mean per descriptor statistic
(``sensor="mean"``). Undefined values stay ``NaN`` (never imputed) and are counted per test.

Sign convention: ``group = 1`` encodes ``positive_group`` and ``group = 0`` encodes
``negative_group`` (written to ``effects.csv``, ``age_interaction.csv``, and ``summary.json``).
Every effect is oriented as **``positive_group`` minus ``negative_group``** (positive Hedges'
:math:`g` = higher in ``positive_group``; positive ``coef_group_age`` = steeper age slope in
``positive_group``).

- ``effects.csv``: group names, valid/missing counts, group means, small-sample Hedges'
  :math:`g` (times :math:`J = 1 - 3 / (4(n_1 + n_2 - 2) - 1)`), 95% percentile bootstrap CI
  via :func:`scipy.stats.bootstrap`, Welch two-sided ``p_value``, and within-condition
  Benjamini-Hochberg ``q_value`` via :func:`coco_pipe.decoding.benjamini_hochberg` (leaving
  ``NaN`` as ``NaN``). For ``agg_ratio_theta_beta`` on ``mean``, ``Fz``, and ``Cz``, adds
  ``ci90_low``, ``ci90_high`` from the same bootstrap distribution and ``equivalent`` (strictly
  inside ``(-equivalence_bound, equivalence_bound)``).
- ``age_interaction.csv`` (cohorts spanning >= 2 age groups only): OLS
  ``y ~ group + age + group:age + sex`` via :func:`numpy.linalg.lstsq` on ``mean_exponent`` and
  ``mean_offset`` (``mean`` and each sensor), with ``age`` centred on the cohort mean and
  constant covariates dropped; reports ``coef_group_age``, 95% bootstrap CI,
  ``p_bootstrap = min(1, 2 * min((k_le + 1) / (B + 1), (k_ge + 1) / (B + 1)))`` (``B`` finite
  resamples; ``k_le``/``k_ge`` counts ``<= 0``/``>= 0``), and counts.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.decoding import benjamini_hochberg, write_run_status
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

TBR_MEASURE = "agg_ratio_theta_beta"
TBR_SENSORS = frozenset({"mean", "Fz", "Cz"})
APERIODIC_MEASURES = frozenset({"mean_exponent", "mean_offset"})


@dataclass
class ConditionData:
    """One-row-per-child descriptor table (``NaN`` preserved) and metadata for one condition."""

    values: pd.DataFrame  # index: child, columns: MultiIndex(descriptor, family, sensor)
    meta: pd.DataFrame
    dropped_columns: list[dict[str, str]]
    qc_dropped_children: list[str]


# ---------------------------------------------------------------- loading


def _group_names(eval_spec: Mapping[str, Any], meta: pd.DataFrame) -> tuple[str, str]:
    """Resolve ``(positive_group, negative_group)`` for the cohort's binary eval."""
    name = str(eval_spec.get("name", ""))
    if "_vs_" in name:
        pos, neg = name.split("_vs_", 1)
        return pos, neg
    by_code = {code: str(label) for label, code in meta.attrs["label_encoding"].items()}
    return by_code[1], by_code[0]


def _collapse_child_meta(meta_raw: pd.DataFrame, cond: str) -> pd.DataFrame:
    """Validate child metadata across runs and collapse to one row per child with ``n_runs``."""
    grouped = meta_raw.groupby(level=0, sort=False)
    for col in meta_raw.columns:
        bad = grouped[col].nunique(dropna=(col != "y")) > 1
        if bad.any():
            children = ", ".join(bad.index[bad].astype(str))
            raise ValueError(f"Inconsistent {col!r} across runs in {cond} for children: {children}")
    collapsed = grouped.first()
    collapsed["n_runs"] = grouped.size().astype(int)
    return collapsed


def load_inputs(
    config: Mapping[str, Any], plan: DescriptorEffectsPlan
) -> tuple[dict[str, ConditionData], str, str]:
    """Load each condition identically to classical decoding's flat unit (one row per child)."""
    matched = bool(config.get("matched", False))
    scope_cfg = {
        **config,
        "input_mode": "descriptors",
        "representation": "recording",
        "matched": False,
    }
    data: dict[str, ConditionData] = {}
    pos_group = neg_group = ""

    for cond in plan.conditions:
        container, meta, label = load_condition_scope(scope_cfg, cond, plan.target)
        if not pos_group:
            pos_group, neg_group = _group_names(plan.target, meta)

        drop_df = (container.meta or {}).get("dropped_feature_columns")
        dropped = []
        if isinstance(drop_df, pd.DataFrame) and not drop_df.empty:
            ren = drop_df[["column", "drop_reason"]].rename(columns={"drop_reason": "reason"})
            dropped = ren.astype(str).to_dict("records")

        before = set(meta["group_id"].astype(str))
        container, keep = apply_unit_qc(container, container, scope_cfg)
        meta, label = meta.iloc[keep].reset_index(drop=True), label[keep]
        qc_dropped = sorted(before - set(meta["group_id"].astype(str)))

        if matched:
            rows = eligible_rows(
                container,
                matched=True,
                group_filters=config.get("group_filters"),
                covariates=config.get("match_covariates"),
                pooled=False,
            )
            container = container.isel(obs=rows)
            meta, label = meta.iloc[rows].reset_index(drop=True), label[rows]

        child_ids = pd.Index(meta["group_id"].astype(str), name="child")
        age = pd.to_numeric(np.asarray(container.coords["age"]), errors="coerce")
        meta_cols = dict.fromkeys(("age_group", "sex", *plan.covariates))
        meta_raw = pd.DataFrame(
            {
                "y": pd.Series(label, index=child_ids, dtype=int),
                "age": pd.Series(age, index=child_ids),
                **{
                    k: pd.Series(container.coords[k], index=child_ids)
                    for k in meta_cols
                    if k in container.coords
                },
            },
            index=child_ids,
        )
        meta_df = _collapse_child_meta(meta_raw, cond)

        keys = ("feature_measure", "feature_family", "feature_channel")
        cols_idx = pd.MultiIndex.from_arrays(
            [np.asarray(container.coords[k], dtype=str) for k in keys],
            names=["descriptor", "family", "sensor"],
        )
        X = np.asarray(container.X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, np.nan)
        per_sensor = pd.DataFrame(X, index=child_ids, columns=cols_idx)
        per_sensor = per_sensor.groupby(level=0, sort=False).mean()
        ch_mean = per_sensor.T.groupby(level=["descriptor", "family"], sort=False).mean().T
        ch_mean.columns = pd.MultiIndex.from_tuples(
            [(d, f, "mean") for d, f in ch_mean.columns], names=cols_idx.names
        )
        data[cond] = ConditionData(
            pd.concat([ch_mean, per_sensor], axis=1), meta_df, dropped, qc_dropped
        )
    return data, pos_group, neg_group


# ---------------------------------------------------------------- effect sizes


def _hedges_g(x1: np.ndarray, x0: np.ndarray, axis: int = -1) -> np.ndarray:
    """Small-sample-corrected Hedges' g (positive_group minus negative_group)."""
    n1, n0 = x1.shape[axis], x0.shape[axis]
    df = n1 + n0 - 2
    j = 1.0 - 3.0 / (4.0 * df - 1.0)
    m1, m0 = np.mean(x1, axis=axis), np.mean(x0, axis=axis)
    v1, v0 = np.var(x1, axis=axis, ddof=1), np.var(x0, axis=axis, ddof=1)
    sp = np.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / df)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((sp > 0.0) & np.isfinite(sp), j * (m1 - m0) / sp, np.nan)


def compute_effects(
    data: Mapping[str, ConditionData],
    plan: DescriptorEffectsPlan,
    pos_group: str,
    neg_group: str,
) -> pd.DataFrame:
    """Compute per-descriptor Hedges' g, bootstrap CIs, Welch p, BH q, and TBR equivalence."""
    alpha, bound = 1.0 - plan.ci, plan.equivalence_bound
    ci_q = [alpha / 2.0, 1.0 - alpha / 2.0]
    seeds = np.random.SeedSequence(plan.random_state).spawn(max(len(data), 1))
    frames: list[pd.DataFrame] = []

    for seed, (cond, d) in zip(seeds, data.items(), strict=False):
        rng = np.random.default_rng(seed)
        X = d.values.to_numpy(dtype=np.float64)
        pos_mask = d.meta["y"].to_numpy(dtype=int) == 1
        X1, X0 = X[pos_mask], X[~pos_mask]
        rows: list[dict[str, Any]] = []

        for j, (desc, fam, sens) in enumerate(d.values.columns):
            x1 = X1[np.isfinite(X1[:, j]), j]
            x0 = X0[np.isfinite(X0[:, j]), j]
            n1, n0 = len(x1), len(x0)
            g_val = ci_lo = ci_hi = p_val = c90_lo = c90_hi = float("nan")
            equiv: Any = np.nan

            if n1 >= 2 and n0 >= 2:
                g_val = float(_hedges_g(x1, x0))
                if np.var(x1, ddof=1) > 0.0 or np.var(x0, ddof=1) > 0.0:
                    p_val = float(stats.ttest_ind(x1, x0, equal_var=False).pvalue)
                if np.isfinite(g_val):
                    res = stats.bootstrap(
                        (x1, x0),
                        _hedges_g,
                        n_resamples=plan.n_resamples,
                        confidence_level=plan.ci,
                        method="percentile",
                        vectorized=True,
                        rng=rng,
                    )
                    draws = res.bootstrap_distribution
                    draws = draws[np.isfinite(draws)]
                    if draws.size:
                        ci_lo, ci_hi = (float(v) for v in np.quantile(draws, ci_q))
                        if fam == "band" and desc == TBR_MEASURE and sens in TBR_SENSORS:
                            c90_lo, c90_hi = (float(v) for v in np.quantile(draws, [0.05, 0.95]))
                            equiv = bool(c90_lo > -bound and c90_hi < bound)

            rows.append(
                {
                    "descriptor": desc,
                    "family": fam,
                    "sensor": sens,
                    "condition": cond,
                    "positive_group": pos_group,
                    "negative_group": neg_group,
                    "n_pos": n1,
                    "n_neg": n0,
                    "n_missing_pos": X1.shape[0] - n1,
                    "n_missing_neg": X0.shape[0] - n0,
                    "mean_pos": float(x1.mean()) if n1 else float("nan"),
                    "mean_neg": float(x0.mean()) if n0 else float("nan"),
                    "hedges_g": g_val,
                    "ci95_low": ci_lo,
                    "ci95_high": ci_hi,
                    "p_value": p_val,
                    "q_value": float("nan"),
                    "ci90_low": c90_lo,
                    "ci90_high": c90_hi,
                    "equivalent": equiv,
                }
            )
        if rows:
            frame = pd.DataFrame(rows)
            frame["q_value"], _ = benjamini_hochberg(frame["p_value"].to_numpy())
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------- age interaction


def _spans_multiple_age_groups(
    config: Mapping[str, Any], data: Mapping[str, ConditionData]
) -> bool:
    cols, vals = config.get("filter_col") or [], config.get("filter_val") or []
    for col, vs in zip(cols, vals, strict=False):
        if str(col) == "age_group" and vs is not None and len({str(v) for v in vs}) < 2:
            return False
    seen = [
        d.meta["age_group"].dropna().astype(str) for d in data.values() if "age_group" in d.meta
    ]
    return not seen or len(set(pd.concat(seen))) >= 2


def _lstsq_slope(A: np.ndarray, y: np.ndarray) -> float:
    if A.shape[1] > 4:
        keep = np.ptp(A[:, 4:], axis=0) > 0.0
        if not keep.all():
            A = A[:, np.concatenate([np.arange(4), 4 + np.flatnonzero(keep)])]
    if len(y) <= A.shape[1]:
        return float("nan")
    beta, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
    return float(beta[3]) if rank == A.shape[1] else float("nan")


def _fit_age_interaction(
    cond: str,
    spec: tuple[str, str, str],
    cdata: ConditionData,
    mean_age: float,
    plan: DescriptorEffectsPlan,
    pos_group: str,
    neg_group: str,
    seed: np.random.SeedSequence,
) -> dict[str, Any]:
    y = cdata.values[spec].to_numpy(dtype=np.float64)
    meta = cdata.meta
    g, age = meta["y"].to_numpy(dtype=np.float64), meta["age"].to_numpy(dtype=np.float64)
    valid = np.isfinite(y) & np.isfinite(g) & np.isfinite(age)
    active = [
        c for c in plan.covariates if c in meta and meta.loc[valid, c].dropna().nunique() >= 2
    ]
    for c in active:
        valid &= meta[c].notna().to_numpy()

    idx = np.flatnonzero(valid)
    y_v, g_v, age_c = y[idx], g[idx], age[idx] - mean_age
    n, n_pos, n_neg = len(idx), int((g_v == 1).sum()), int((g_v == 0).sum())
    coef = lo = hi = p_boot = float("nan")

    if n_pos >= 2 and n_neg >= 2:
        parts = [np.ones(n), g_v, age_c, g_v * age_c]
        if active := [c for c in active if meta.iloc[idx][c].nunique() >= 2]:
            cov = pd.get_dummies(meta.iloc[idx][active].astype(str), drop_first=True, dtype=float)
            parts.append(cov.to_numpy())
        A = np.column_stack(parts)
        coef = _lstsq_slope(A, y_v)
        if np.isfinite(coef):
            rng = np.random.default_rng(seed)
            pos_i, neg_i = np.flatnonzero(g_v == 1), np.flatnonzero(g_v == 0)
            bp = rng.integers(0, len(pos_i), size=(plan.n_resamples, len(pos_i)))
            bn = rng.integers(0, len(neg_i), size=(plan.n_resamples, len(neg_i)))
            boot = np.array(
                [
                    _lstsq_slope(A[i := np.concatenate([pos_i[bp[b]], neg_i[bn[b]]])], y_v[i])
                    for b in range(plan.n_resamples)
                ]
            )
            boot = boot[np.isfinite(boot)]
            if boot.size:
                alpha = 1.0 - plan.ci
                lo, hi = (float(x) for x in np.quantile(boot, [alpha / 2.0, 1.0 - alpha / 2.0]))
                k_le, k_ge = int(np.sum(boot <= 0.0)), int(np.sum(boot >= 0.0))
                p_boot = min(1.0, 2.0 * (min(k_le, k_ge) + 1) / (boot.size + 1))

    return {
        "descriptor": spec[0],
        "family": spec[1],
        "sensor": spec[2],
        "condition": cond,
        "positive_group": pos_group,
        "negative_group": neg_group,
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_missing": len(y) - n,
        "coef_group_age": coef,
        "ci95_low": lo,
        "ci95_high": hi,
        "p_bootstrap": p_boot,
    }


def compute_age_interactions(
    data: Mapping[str, ConditionData],
    plan: DescriptorEffectsPlan,
    pos_group: str,
    neg_group: str,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Fit ``group x age`` interactions for aperiodic exponent and offset per condition."""
    ages = pd.concat([d.meta["age"] for d in data.values()])
    ages = ages[~ages.index.duplicated()].dropna()
    mean_age = float(ages.mean()) if not ages.empty else float("nan")
    tasks = [
        (cond, spec)
        for cond, d in data.items()
        for spec in d.values.columns
        if spec[1] == "param" and spec[0] in APERIODIC_MEASURES
    ]
    if not tasks:
        return pd.DataFrame()
    seeds = np.random.SeedSequence([plan.random_state, 1]).spawn(len(tasks))
    rows = Parallel(n_jobs=resolve_n_jobs(n_jobs))(
        delayed(_fit_age_interaction)(
            cond, spec, data[cond], mean_age, plan, pos_group, neg_group, seed
        )
        for (cond, spec), seed in zip(tasks, seeds, strict=True)
    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- run & CLI


def _counts(y: pd.Series) -> dict[str, int]:
    return {"pos": int((y == 1).sum()), "neg": int((y == 0).sum())}


def run(config: dict[str, Any]) -> Path:
    """Run descriptor effect sizes, TBR equivalence, and aperiodic group x age tests."""
    config = {"session_col": "session", "n_jobs": -1, **config}
    plan = build_descriptor_effects_plan(config)
    _, derivative_root, *_ = resolve_decoding_paths(config, input_mode="descriptor_effects")
    derivative_root.mkdir(parents=True, exist_ok=True)

    data, pos_group, neg_group = load_inputs(config, plan)
    effects = compute_effects(data, plan, pos_group, neg_group)
    effects.to_csv(derivative_root / "effects.csv", index=False)

    age_df = None
    if _spans_multiple_age_groups(config, data):
        age_df = compute_age_interactions(
            data, plan, pos_group, neg_group, n_jobs=int(config.get("n_jobs", 1))
        )
        age_df.to_csv(derivative_root / "age_interaction.csv", index=False)

    tbr = effects.query(
        "family == 'band' and descriptor == @TBR_MEASURE and sensor in @TBR_SENSORS"
    )
    ap_eff = effects.query(
        "family == 'param' and descriptor in @APERIODIC_MEASURES and sensor == 'mean'"
    )
    ap_age = (
        age_df.query("sensor == 'mean'")
        if age_df is not None and not age_df.empty
        else pd.DataFrame()
    )
    summary = {
        "positive_group": pos_group,
        "negative_group": neg_group,
        "n_children": {c: _counts(d.meta["y"]) for c, d in data.items()},
        "n_children_multi_run": {c: int((d.meta["n_runs"] > 1).sum()) for c, d in data.items()},
        "qc_dropped_children": {c: d.qc_dropped_children for c, d in data.items()},
        "columns_dropped_by_qc": {c: d.dropped_columns for c, d in data.items()},
        "tbr_effects": json.loads(tbr.to_json(orient="records")),
        "aperiodic_channel_mean_effects": json.loads(ap_eff.to_json(orient="records")),
        "aperiodic_channel_mean_age_interaction": json.loads(ap_age.to_json(orient="records")),
    }
    (derivative_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_run_status(derivative_root, "SUCCESS")
    logger.info("Descriptor effects written to %s", derivative_root)
    return derivative_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cohort_config", required=True, help="Cohort config (configs/cohorts/).")
    parser.add_argument("--analysis_config", required=True, help="Analysis config.")
    parser.add_argument("--matched", action="store_true", help="Match the cohort's groups.")
    for flag in ("--bids_root", "--metadata", "--descriptor_table_path", "--derivative_root"):
        parser.add_argument(flag, default=None)
    parser.add_argument("--desc", default="base", choices=["base", "baserejected"])
    parser.add_argument("--n_jobs", type=int, default=None)
    logging.basicConfig(level=logging.INFO)
    run(resolve_cli_config(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
