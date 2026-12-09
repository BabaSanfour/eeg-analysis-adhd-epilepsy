#!/usr/bin/env python3
"""Child-level descriptor effect sizes, TBR equivalence, and aperiodic group x age interaction.

Compares a cohort's two groups (first eval, as in child-level decoding) on recording-level
descriptors after classical decoding QC (column pruning and measure-grouped outlier QC; with
``--matched``, groups are matched per condition after QC and two-label removal). Each child
(``patient_group_id``) contributes one value per descriptor and condition (recording mean,
preserving ``NaN``); two-label children are excluded and listed in ``summary.json``. Every
per-sensor column is analysed together with one channel mean per descriptor statistic
(``sensor="mean"``). Undefined values stay ``NaN`` (never imputed) and are counted per test.

- ``effects.csv``: group counts/means, small-sample Hedges' :math:`g` (pos minus neg over
  pooled SD, times :math:`J = 1 - 3 / (4(n_1 + n_2 - 2) - 1)`), percentile bootstrap 95% CI
  (within-group child resamples, fixed seed), Welch two-sided :math:`t`-test :math:`p`, and
  within-condition Benjamini-Hochberg :math:`q` (keeping ``NaN`` :math:`p` as ``NaN``). For
  ``agg_ratio_theta_beta`` on ``mean``, ``Fz``, ``Cz``, adds 90% CI (``ci90_low``, ``ci90_high``)
  and ``equivalent`` (strictly inside ``(-equivalence_bound, equivalence_bound)``).
- ``age_interaction.csv`` (cohorts spanning >= 2 age groups only): OLS
  ``y ~ group + age + group:age + sex`` via :func:`numpy.linalg.lstsq` on ``mean_exponent`` and
  ``mean_offset`` (``mean`` and each sensor), with ``age`` centred on the cohort mean and
  constant covariates dropped; reports slope, 95% bootstrap CI, bootstrap :math:`p`, and ``n``.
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
from coco_pipe.decoding import write_run_status
from coco_pipe.utils import resolve_n_jobs
from joblib import Parallel, delayed
from scipy import stats

from eeg_adhd_epilepsy.analysis.child_level import _add_labels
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
    """Child-level descriptor table (``NaN`` preserved) and metadata for one condition."""

    values: pd.DataFrame  # index: child, columns: MultiIndex(descriptor, family, sensor)
    meta: pd.DataFrame
    dropped_columns: list[dict[str, str]]
    qc_dropped_children: list[str]


# ---------------------------------------------------------------- loading


def load_inputs(
    config: Mapping[str, Any], plan: DescriptorEffectsPlan
) -> tuple[dict[str, ConditionData], list[str]]:
    """Load conditions via the shared loader, apply QC and optional matching, and aggregate."""
    matched = bool(config.get("matched", False))
    scope_cfg = {
        **config,
        "input_mode": "descriptors",
        "representation": "recording",
        "matched": False,
    }
    loaded, labels = [], {}

    for cond in plan.conditions:
        container, meta, label = load_condition_scope(scope_cfg, cond, plan.target)
        drop_df = (container.meta or {}).get("dropped_feature_columns")
        dropped = []
        if isinstance(drop_df, pd.DataFrame) and not drop_df.empty:
            ren = drop_df[["column", "drop_reason"]].rename(columns={"drop_reason": "reason"})
            dropped = ren.astype(str).to_dict("records")
        before = set(meta["group_id"].astype(str))
        container, keep = apply_unit_qc(container, container, scope_cfg)
        meta, label = meta.iloc[keep].reset_index(drop=True), label[keep]
        qc_dropped = sorted(before - set(meta["group_id"].astype(str)))
        _add_labels(labels, meta["group_id"].astype(str).to_numpy(), label)
        loaded.append((cond, container, meta, dropped, qc_dropped))

    two_labels = sorted(c for c, v in labels.items() if v is None)
    clean_labels = {c: int(v) for c, v in labels.items() if v is not None}
    if two_labels:
        logger.warning("%d children with two labels left out: %s", len(two_labels), two_labels)

    data: dict[str, ConditionData] = {}
    for cond, container, meta, dropped, qc_dropped in loaded:
        if two_labels:
            keep = np.flatnonzero(~meta["group_id"].astype(str).isin(two_labels).to_numpy())
            container, meta = container.isel(obs=keep), meta.iloc[keep].reset_index(drop=True)
        if matched:
            rows = eligible_rows(
                container,
                matched=True,
                group_filters=config.get("group_filters"),
                covariates=config.get("match_covariates"),
                pooled=False,
            )
            container, meta = container.isel(obs=rows), meta.iloc[rows].reset_index(drop=True)

        keys = ("feature_measure", "feature_family", "feature_channel")
        cols_idx = pd.MultiIndex.from_arrays(
            [np.asarray(container.coords[k], dtype=str) for k in keys],
            names=["descriptor", "family", "sensor"],
        )
        child_ids = pd.Index(meta["group_id"].astype(str), name="child")
        X = np.asarray(container.X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, np.nan)
        per_sensor = pd.DataFrame(X, index=child_ids, columns=cols_idx).groupby(level=0).mean()
        ch_mean = per_sensor.T.groupby(level=["descriptor", "family"], sort=False).mean().T
        ch_mean.columns = pd.MultiIndex.from_tuples(
            [(d, f, "mean") for d, f in ch_mean.columns], names=cols_idx.names
        )
        values = pd.concat([ch_mean, per_sensor], axis=1)
        children = values.index

        age = pd.to_numeric(np.asarray(container.coords["age"]), errors="coerce")
        meta_cols = {
            "y": pd.Series([clean_labels[c] for c in children], index=children, dtype=int),
            "age": pd.Series(age, index=child_ids).groupby(level=0).mean().reindex(children),
            **{
                k: pd.Series(container.coords[k], index=child_ids)
                .groupby(level=0)
                .first()
                .reindex(children)
                for k in ("age_group", *plan.covariates)
                if k in container.coords
            },
        }
        data[cond] = ConditionData(
            values, pd.DataFrame(meta_cols, index=children), dropped, qc_dropped
        )
    return data, two_labels


# ---------------------------------------------------------------- effect sizes


def _bootstrap_hedges_g(
    X1: np.ndarray, X0: np.ndarray, n_resamples: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Observed Hedges' g, within-group bootstrap distribution, and Welch p for complete columns."""
    n1, k = X1.shape
    n0, df = X0.shape[0], X1.shape[0] + X0.shape[0] - 2
    j = 1.0 - 3.0 / (4.0 * df - 1.0)
    m1, m0 = X1.mean(axis=0), X0.mean(axis=0)
    v1, v0 = X1.var(axis=0, ddof=1), X0.var(axis=0, ddof=1)
    sp = np.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / df)

    p_vals = np.full(k, np.nan, dtype=np.float64)
    varying = (v1 > 0.0) | (v0 > 0.0)
    if varying.any():
        p_vals[varying] = stats.ttest_ind(X1[:, varying], X0[:, varying], equal_var=False).pvalue

    Z1, Z0 = X1 - m1, X0 - m0
    W1 = rng.multinomial(n1, np.full(n1, 1.0 / n1), size=n_resamples).astype(np.float64)
    W0 = rng.multinomial(n0, np.full(n0, 1.0 / n0), size=n_resamples).astype(np.float64)
    mz1, mz0 = (W1 @ Z1) / n1, (W0 @ Z0) / n0
    v1_b = np.maximum(((W1 @ (Z1 * Z1)) - n1 * (mz1 * mz1)) / (n1 - 1), 0.0)
    v0_b = np.maximum(((W0 @ (Z0 * Z0)) - n0 * (mz0 * mz0)) / (n0 - 1), 0.0)
    sp_b = np.sqrt(((n1 - 1) * v1_b + (n0 - 1) * v0_b) / df)
    with np.errstate(divide="ignore", invalid="ignore"):
        g_obs = np.where((sp > 0.0) & np.isfinite(sp), j * (m1 - m0) / sp, np.nan)
        diff_b = (m1 + mz1) - (m0 + mz0)
        g_boot = np.where((sp_b > 0.0) & np.isfinite(sp_b), j * diff_b / sp_b, np.nan)
    return g_obs, g_boot, p_vals


def compute_effects(data: Mapping[str, ConditionData], plan: DescriptorEffectsPlan) -> pd.DataFrame:
    """Compute per-descriptor Hedges' g, bootstrap CIs, Welch p, BH q, and TBR equivalence."""
    alpha, bound = 1.0 - plan.ci, plan.equivalence_bound
    ci_q = [alpha / 2.0, 1.0 - alpha / 2.0]
    seeds = np.random.SeedSequence(plan.random_state).spawn(max(len(data), 1))
    frames: list[pd.DataFrame] = []

    for seed, (cond, d) in zip(seeds, data.items(), strict=False):
        specs = list(d.values.columns)
        m = len(specs)
        if not m:
            continue
        rng = np.random.default_rng(seed)
        pos_mask = d.meta["y"].to_numpy(dtype=int) == 1
        df1, df0 = d.values.iloc[pos_mask], d.values.iloc[~pos_mask]
        X1, X0 = df1.to_numpy(dtype=np.float64), df0.to_numpy(dtype=np.float64)
        f1, f0 = np.isfinite(X1), np.isfinite(X0)
        n1, n0 = f1.sum(axis=0).astype(int), f0.sum(axis=0).astype(int)
        g_arr, ci_lo, ci_hi, p_arr, c90_lo, c90_hi = (np.full(m, np.nan) for _ in range(6))
        equiv = np.full(m, np.nan, dtype=object)

        groups: dict[tuple[bytes, bytes], list[int]] = {}
        for j in range(m):
            if n1[j] >= 2 and n0[j] >= 2:
                groups.setdefault((f1[:, j].tobytes(), f0[:, j].tobytes()), []).append(j)

        for idxs in groups.values():
            ref = idxs[0]
            g_obs, g_boot, p_sub = _bootstrap_hedges_g(
                X1[f1[:, ref]][:, idxs], X0[f0[:, ref]][:, idxs], plan.n_resamples, rng
            )
            for loc, j in enumerate(idxs):
                g_arr[j], p_arr[j] = g_obs[loc], p_sub[loc]
                draws = g_boot[np.isfinite(g_boot[:, loc]), loc]
                if not np.isfinite(g_obs[loc]) or not draws.size:
                    continue
                ci_lo[j], ci_hi[j] = np.quantile(draws, ci_q)
                desc, fam, sens = specs[j]
                if fam == "band" and desc == TBR_MEASURE and sens in TBR_SENSORS:
                    lo90, hi90 = np.quantile(draws, [0.05, 0.95])
                    c90_lo[j], c90_hi[j] = float(lo90), float(hi90)
                    equiv[j] = bool(lo90 > -bound and hi90 < bound)

        q_arr = np.full(m, np.nan)
        valid_p = np.isfinite(p_arr)
        if valid_p.any():
            q_arr[valid_p] = stats.false_discovery_control(p_arr[valid_p], method="bh")

        desc_col, fam_col, sens_col = zip(*specs, strict=True)
        frames.append(
            pd.DataFrame(
                {
                    "descriptor": desc_col,
                    "family": fam_col,
                    "sensor": sens_col,
                    "condition": cond,
                    "n_pos": n1,
                    "n_neg": n0,
                    "n_missing_pos": X1.shape[0] - n1,
                    "n_missing_neg": X0.shape[0] - n0,
                    "mean_pos": df1.mean().to_numpy(dtype=np.float64),
                    "mean_neg": df0.mean().to_numpy(dtype=np.float64),
                    "hedges_g": g_arr,
                    "ci95_low": ci_lo,
                    "ci95_high": ci_hi,
                    "p_value": p_arr,
                    "q_value": q_arr,
                    "ci90_low": c90_lo,
                    "ci90_high": c90_hi,
                    "equivalent": equiv,
                }
            )
        )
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
    coef = lo = hi = p_val = float("nan")

    if n_pos >= 2 and n_neg >= 2:
        parts = [np.ones(n), g_v, age_c, g_v * age_c]
        if active := [c for c in active if meta.iloc[idx][c].nunique() >= 2]:
            parts.append(
                pd.get_dummies(
                    meta.iloc[idx][active].astype(str), drop_first=True, dtype=float
                ).to_numpy()
            )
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
                p_val = float(min(1.0, 2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0))))

    return {
        "descriptor": spec[0],
        "family": spec[1],
        "sensor": spec[2],
        "condition": cond,
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_missing": len(y) - n,
        "coef_group_age": coef,
        "ci95_low": lo,
        "ci95_high": hi,
        "p_value": p_val,
    }


def compute_age_interactions(
    data: Mapping[str, ConditionData], plan: DescriptorEffectsPlan, n_jobs: int = 1
) -> pd.DataFrame:
    """Fit ``group x age`` interactions for aperiodic exponent and offset per condition."""
    ages = pd.concat([d.meta["age"] for d in data.values()]).groupby(level=0).mean().dropna()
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
        delayed(_fit_age_interaction)(cond, spec, data[cond], mean_age, plan, seed)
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

    data, two_labels = load_inputs(config, plan)
    effects = compute_effects(data, plan)
    effects.to_csv(derivative_root / "effects.csv", index=False)

    age_df = None
    if _spans_multiple_age_groups(config, data):
        age_df = compute_age_interactions(data, plan, n_jobs=int(config.get("n_jobs", 1)))
        age_df.to_csv(derivative_root / "age_interaction.csv", index=False)

    all_y = pd.concat([d.meta["y"] for d in data.values()])
    all_y = all_y[~all_y.index.duplicated()]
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
        "n_children": {
            "total": _counts(all_y),
            **{c: _counts(d.meta["y"]) for c, d in data.items()},
        },
        "children_left_out": {
            "two_labels": two_labels,
            "qc_outlier": {c: d.qc_dropped_children for c, d in data.items()},
        },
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
