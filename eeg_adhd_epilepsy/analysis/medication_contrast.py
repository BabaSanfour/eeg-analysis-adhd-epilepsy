#!/usr/bin/env python3
"""Does stimulant medication bring ADHD children's EEG towards that of controls?

Children (one first recording each) are controls, unmedicated ADHD or medicated ADHD
(methylphenidate or lisdexamfetamine). Each child is described by its mean frozen
foundation-model embedding per condition (EO, EC), and every contrast is decoded the same
way: a logistic regression per model and condition (fold-local scaling, PCA, via
:class:`coco_pipe.decoding.Experiment`), rank-averaged over those that the child has, out of
fold over repeated stratified 5-fold splits.

Groups of different size or make-up are never compared directly. Where a contrast is
set against a smaller group (``reference``), each of many draws takes controls with the
reference's make-up in every cell of :data:`COVARIATES` (epilepsy, autism, age group, sex),
:data:`CONTROL_RATIO` times its size, and the larger ADHD group at the reference's size and
make-up; the reference and the drawn group are each set against the same drawn controls,
so they differ only in medication and the covariates carry nothing.

The cohort is any ADHD-vs-controls config (a family or stratum of
``configs/cohorts/medicated_adhd_vs_controls/pooled``) with its ADHD group widened in memory
to every ADHD child, medicated or not (:func:`widen_cohort`).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from coco_pipe.decoding import CVConfig, Experiment
from coco_pipe.io import DataContainer
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from eeg_adhd_epilepsy.analysis.child_level import (
    CONDITIONS,
    _load_scope,
    late_fusion,
    linear_experiment_config,
)

logger = logging.getLogger(__name__)

COVARIATES = ("epilepsy", "autism", "age_group", "sex")
CONTROL_RATIO = 2
MIN_GROUP = 20
DRUGS = {"Methylphenidate": "methylphenidate", "Lisdexamfetamine": "lisdexamfetamine"}


def widen_cohort(config: dict) -> dict:
    """Copy ``config`` with its ADHD group(s) no longer filtered on medication."""
    widened = {**config, "dataset_name": f"contrast_{config['dataset_name']}"}
    widened["group_filters"] = [
        {k: v for k, v in group.items() if k not in ("psychostimulant", "psychostimulant_category")}
        if [str(v) for v in group.get("adhd", [])] == ["1"]
        else dict(group)
        for group in config["group_filters"]
    ]
    return widened


def _check_size(*groups) -> None:
    if min(len(g) for g in groups) < MIN_GROUP:
        raise ValueError(f"A group has fewer than {MIN_GROUP} children: {[len(g) for g in groups]}")


def child_groups(meta: pd.DataFrame) -> pd.Series:
    """control, unmedicated or medicated, per child."""
    adhd = pd.to_numeric(meta["adhd"], errors="coerce") == 1
    medicated = pd.to_numeric(meta["psychostimulant"], errors="coerce") == 1
    group = np.where(~adhd, "control", np.where(medicated, "medicated", "unmedicated"))
    return pd.Series(group, index=meta.index, name="group")


def matched_draw(
    pool: pd.DataFrame,
    reference: pd.DataFrame,
    rng: np.random.Generator,
    covariates=COVARIATES,
    ratio: int = 1,
) -> pd.Index:
    """Children of ``pool``, ``ratio`` times as many as ``reference`` has in every covariate
    cell, via :meth:`DataContainer.balance`.

    Drops the last covariate (and so on) while a cell of the reference has more children
    than the pool has in it. Without covariates it is a random draw of that size.
    """
    combined = pd.concat([reference, pool])
    role = np.array(["reference"] * len(reference) + ["pool"] * len(pool), dtype=object)
    coords = {
        "feature": np.array(["_"], dtype=object),
        "_role": role,
        **{c: combined[c].astype(str).to_numpy() for c in covariates},
    }
    container = DataContainer(
        X=np.zeros((len(combined), 1), dtype=float),
        dims=("obs", "feature"),
        coords=coords,
        ids=combined.index.to_numpy(),
    )
    ratio_map = {"reference": 1, "pool": ratio}
    if not covariates:
        balanced = container.balance(target="_role", ratio=ratio_map, random_state=rng)
        if (balanced.coords["_role"] == "reference").sum() < len(reference):
            raise ValueError("The pool is smaller than the reference.")
        return pd.Index(balanced.ids[balanced.coords["_role"] == "pool"])
    for k in range(len(covariates), 0, -1):
        try:
            balanced = container.balance(
                target="_role",
                covariates=list(covariates[:k]),
                ratio=ratio_map,
                random_state=rng,
            )
        except ValueError:
            continue
        if (balanced.coords["_role"] == "reference").sum() == len(reference):
            return pd.Index(balanced.ids[balanced.coords["_role"] == "pool"])
    raise ValueError("The pool is smaller than the reference.")


def contrast_scores(
    blocks: dict[str, pd.DataFrame], y: pd.Series, n_repeats: int = 3, seed: int = 0
) -> pd.Series:
    """Out-of-fold scores of ``y``'s children, late-fused over blocks, mean over repeats."""
    runs = []
    for repeat in range(n_repeats):
        cfg = linear_experiment_config(
            n_components=10,
            cv=CVConfig(
                strategy="stratified", n_splits=5, shuffle=True, random_state=seed + repeat
            ),
            seed=seed,
        )
        per_block = {}
        for name, block in blocks.items():
            have = y.index.intersection(block.index)
            ys = y.loc[have]
            if ys.nunique() < 2 or ys.value_counts().min() < 5:
                continue
            res = Experiment(cfg).run(
                block.loc[have].to_numpy(dtype=float),
                ys.to_numpy(dtype=int),
                sample_ids=have.to_numpy(),
            )
            preds = res.get_predictions()
            per_block[name] = pd.Series(
                preds["y_proba_1"].to_numpy(), index=preds["SampleID"]
            ).reindex(have)
        runs.append(late_fusion(per_block).reindex(y.index))
    return pd.concat(runs, axis=1).mean(axis=1)


def covariate_block(meta: pd.DataFrame) -> pd.DataFrame:
    """The covariates as one-hot columns, the floor every contrast is set against."""
    return pd.get_dummies(meta[list(COVARIATES)].astype(str)).astype(float)


def auc(y: pd.Series, score: pd.Series) -> float:
    """AUC of ``y``'s children that have a score."""
    score = score.reindex(y.index)
    keep = score.notna()
    return float(roc_auc_score(y[keep], score[keep]))


def axis_scores(
    blocks: dict[str, pd.DataFrame], y: pd.Series, others: pd.Index, seed: int = 0
) -> pd.Series:
    """Out-of-fold scores of ``y``'s children and, averaged over the folds' models, of the
    ``others`` (never in training), late-fused over blocks."""
    cfg = linear_experiment_config(
        n_components=10,
        cv=CVConfig(strategy="stratified", n_splits=5, shuffle=True, random_state=seed),
        return_estimator=True,
        seed=seed,
    )
    per_block = {}
    for name, block in blocks.items():
        have = y.index.intersection(block.index)
        ys, extra = y.loc[have], others.intersection(block.index)
        res = Experiment(cfg).run(
            block.loc[have].to_numpy(dtype=float),
            ys.to_numpy(dtype=int),
            sample_ids=have.to_numpy(),
        )
        oof = res.get_predictions().set_index("SampleID")["y_score"]
        ext = pd.Series(
            res.predict(block.loc[extra].to_numpy(dtype=float), method="decision_function"),
            index=extra,
        )
        per_block[name] = pd.concat([oof, ext])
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


def _against_draws(
    blocks, meta, reference, pool, control, n_draws, n_repeats, seed, n_jobs, covariates
):
    """Per draw, controls matched to ``reference`` and a matched draw of ``pool``: AUC of
    ``reference`` and of the drawn ``pool`` children, each vs those controls, and of the
    covariates alone."""
    _check_size(reference, pool, control)

    def one(draw):
        rng = np.random.default_rng(seed + 1000 + draw)
        ref = meta.loc[reference]
        controls = matched_draw(meta.loc[control], ref, rng, covariates, ratio=CONTROL_RATIO)
        chosen = matched_draw(meta.loc[pool], ref, rng, covariates)
        y_ref, y_pool = _labels(reference, controls), _labels(chosen, controls)
        floor = {"covariates": covariate_block(meta)}
        return (
            auc(y_ref, contrast_scores(blocks, y_ref, n_repeats, seed)),
            auc(y_pool, contrast_scores(blocks, y_pool, n_repeats, seed)),
            auc(y_ref, contrast_scores(floor, y_ref, n_repeats, seed)),
        )

    draws = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(d) for d in range(n_draws)))
    difference = draws[:, 0] - draws[:, 1]
    return {
        "reference_auc": _interval(draws[:, 0]),
        "drawn_auc": _interval(draws[:, 1]),
        "difference": _interval(difference),
        "share_of_draws_reference_higher": float((difference > 0).mean()),
        "covariates_auc": _interval(draws[:, 2]),
        "n_reference": int(len(reference)),
        "n_controls": int(CONTROL_RATIO * len(reference)),
        "n_draws": int(len(draws)),
    }, draws[:, :2]


def _direct(blocks, meta, positive, pool, n_draws, n_repeats, seed, n_jobs, covariates):
    """Matched draws of ``pool`` (label 0) vs ``positive`` (label 1): AUC per draw, and
    of the covariates alone."""
    _check_size(positive, pool)

    def one(draw):
        rng = np.random.default_rng(seed + 2000 + draw)
        chosen = matched_draw(meta.loc[pool], meta.loc[positive], rng, covariates)
        y = pd.Series(1, index=positive).combine_first(pd.Series(0, index=chosen)).astype(int)
        return (
            auc(y, contrast_scores(blocks, y, n_repeats, seed)),
            auc(y, contrast_scores({"covariates": covariate_block(meta)}, y, n_repeats, seed)),
        )

    draws = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(d) for d in range(n_draws)))
    return {
        "auc_median": float(np.median(draws[:, 0])),
        "auc_95": [float(np.quantile(draws[:, 0], 0.025)), float(np.quantile(draws[:, 0], 0.975))],
        "share_of_draws_above_chance": float((draws[:, 0] > 0.5).mean()),
        "covariates_auc_median": float(np.median(draws[:, 1])),
        "n_positive": int(len(positive)),
        "n_draws": int(len(draws)),
    }, draws[:, 0]


def run(
    blocks, meta, n_draws=100, n_repeats=3, seed=0, n_jobs=1, covariates=COVARIATES
) -> tuple[dict, pd.DataFrame]:
    """Every contrast, its draws matched on ``covariates`` (none: random draws)."""
    group = child_groups(meta)
    control, unmedicated, medicated = (
        group.index[group == g] for g in ("control", "unmedicated", "medicated")
    )
    drug = meta["psychostimulant_category"].astype(str)
    mph, ldx = (medicated.intersection(drug.index[drug == d]) for d in DRUGS)
    logger.info(
        "%d controls, %d unmedicated, %d medicated (%d methylphenidate, %d lisdexamfetamine)",
        len(control),
        len(unmedicated),
        len(medicated),
        len(mph),
        len(ldx),
    )
    args = (n_draws, n_repeats, seed, n_jobs, tuple(covariates))
    summary, draws = {}, {}

    def attempt(name, columns, fn, *fn_args):
        try:
            summary[name], values = fn(*fn_args)
        except ValueError as error:
            logger.warning("%s skipped: %s", name, error)
            summary[name] = {"skipped": str(error)}
            return
        values = np.asarray(values).reshape(len(values), -1)
        for column, value in zip(columns, values.T):
            draws[column] = value

    attempt(
        "unmedicated_vs_control",
        ["unmedicated_vs_control", "medicated_vs_control"],
        _against_draws,
        blocks,
        meta,
        unmedicated,
        medicated,
        control,
        *args,
    )
    attempt(
        "lisdexamfetamine_vs_control",
        ["lisdexamfetamine_vs_control", "methylphenidate_vs_control"],
        _against_draws,
        blocks,
        meta,
        ldx,
        mph,
        control,
        *args,
    )
    attempt(
        "medicated_vs_unmedicated",
        ["medicated_vs_unmedicated"],
        _direct,
        blocks,
        meta,
        unmedicated,
        medicated,
        *args,
    )
    attempt(
        "methylphenidate_vs_lisdexamfetamine",
        ["methylphenidate_vs_lisdexamfetamine"],
        _direct,
        blocks,
        meta,
        ldx,
        mph,
        *args,
    )
    attempt(
        "axis", ["normalisation_index"], _axis, blocks, meta, unmedicated, medicated, control, *args
    )
    attempt(
        "transfer", ["adhd_index"], _transfer, blocks, meta, unmedicated, medicated, control, *args
    )
    attempt(
        "drug_transfer",
        ["methylphenidate_on_lisdexamfetamine_axis", "lisdexamfetamine_on_methylphenidate_axis"],
        _drug_transfer,
        blocks,
        meta,
        ldx,
        mph,
        control,
        *args,
    )
    summary["matched_on"] = list(covariates)
    summary["n_children"] = {
        "control": len(control),
        "unmedicated": len(unmedicated),
        "medicated": len(medicated),
        "methylphenidate": len(mph),
        "lisdexamfetamine": len(ldx),
    }
    return summary, pd.DataFrame(draws)


def _axis(
    blocks, meta, unmedicated, medicated, control, n_draws, n_repeats, seed, n_jobs, covariates
):
    """Normalisation index of matched draws of medicated children on the axis of
    unmedicated ADHD vs matched controls."""
    _check_size(unmedicated, medicated, control)

    def axis(draw):
        rng = np.random.default_rng(seed + 3000 + draw)
        ref = meta.loc[unmedicated]
        controls = matched_draw(meta.loc[control], ref, rng, covariates, ratio=CONTROL_RATIO)
        chosen = matched_draw(meta.loc[medicated], ref, rng, covariates)
        score = axis_scores(blocks, _labels(unmedicated, controls), chosen, seed)
        return (
            normalisation_index(score, controls, unmedicated, chosen),
            auc(_labels(unmedicated, controls), score),
            auc(_labels(chosen, controls), score),
        )

    axes = np.array(Parallel(n_jobs=n_jobs)(delayed(axis)(d) for d in range(n_draws)))
    return {
        "normalisation_index": _interval(axes[:, 0]),
        "unmedicated_vs_control_auc": _interval(axes[:, 1]),
        "medicated_vs_control_auc": _interval(axes[:, 2]),
    }, axes[:, 0]


def _transfer(
    blocks, meta, unmedicated, medicated, control, n_draws, n_repeats, seed, n_jobs, covariates
):
    """ADHD index of the unmedicated children on the axis of medicated ADHD vs controls,
    both drawn with the unmedicated children's make-up."""
    _check_size(unmedicated, medicated, control)

    def transfer(draw):
        rng = np.random.default_rng(seed + 4000 + draw)
        ref = meta.loc[unmedicated]
        controls = matched_draw(meta.loc[control], ref, rng, covariates, ratio=CONTROL_RATIO)
        chosen = matched_draw(meta.loc[medicated], ref, rng, covariates, ratio=CONTROL_RATIO)
        score = axis_scores(blocks, _labels(chosen, controls), unmedicated, seed)
        return (
            normalisation_index(score, controls, chosen, unmedicated),
            auc(_labels(chosen, controls), score),
            auc(_labels(unmedicated, controls), score),
        )

    values = np.array(Parallel(n_jobs=n_jobs)(delayed(transfer)(d) for d in range(n_draws)))
    return {
        "adhd_index": _interval(values[:, 0]),
        "medicated_vs_control_auc": _interval(values[:, 1]),
        "unmedicated_vs_control_auc": _interval(values[:, 2]),
    }, values[:, 0]


def _drug_transfer(blocks, meta, ldx, mph, control, n_draws, n_repeats, seed, n_jobs, covariates):
    """Each drug's classifier (vs controls) scoring the other drug's children, all drawn with
    the lisdexamfetamine children's make-up."""
    _check_size(ldx, mph, control)

    def transfer(draw):
        rng = np.random.default_rng(seed + 5000 + draw)
        ref = meta.loc[ldx]
        controls = matched_draw(meta.loc[control], ref, rng, covariates, ratio=CONTROL_RATIO)
        chosen = matched_draw(meta.loc[mph], ref, rng, covariates)
        on_ldx = axis_scores(blocks, _labels(ldx, controls), chosen, seed)
        on_mph = axis_scores(blocks, _labels(chosen, controls), ldx, seed)
        return (
            normalisation_index(on_ldx, controls, ldx, chosen),
            normalisation_index(on_mph, controls, chosen, ldx),
            auc(_labels(ldx, controls), on_ldx),
            auc(_labels(chosen, controls), on_mph),
        )

    values = np.array(Parallel(n_jobs=n_jobs)(delayed(transfer)(d) for d in range(n_draws)))
    return {
        "methylphenidate_on_lisdexamfetamine_axis_index": _interval(values[:, 0]),
        "lisdexamfetamine_on_methylphenidate_axis_index": _interval(values[:, 1]),
        "lisdexamfetamine_vs_control_auc": _interval(values[:, 2]),
        "methylphenidate_vs_control_auc": _interval(values[:, 3]),
    }, values[:, :2]


def load_children(args) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Mean embedding per child, model and condition, and each child's covariates."""
    from eeg_adhd_epilepsy.utils.config import resolve_cli_config

    blocks, rows = {}, []
    columns = ["adhd", "psychostimulant", "psychostimulant_category", *COVARIATES]
    for model in args.models:
        config = widen_cohort(
            resolve_cli_config(
                cohort_config=args.cohort_config,
                analysis_config=args.embeddings_config,
                bids_root=args.bids_root,
                desc=args.desc,
                metadata=args.metadata,
                derivative_root=str(args.output_dir),
                embedding_derivative_root=args.embedding_derivative_root,
                embedding_model_key=model,
                representation="recording",
            )
        )
        eval_spec = next(e for e in config["evals"] if e["name"] == args.target)
        for condition in CONDITIONS:
            container, child, _ = _load_scope(config, "foundation_embeddings", condition, eval_spec)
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
    meta = meta[~meta.index.duplicated()]
    return blocks, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--cohort_config",
        default="configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects/total.yaml",
    )
    parser.add_argument("--target", default="med_adhd_vs_ctrl")
    parser.add_argument("--desc", default="base", choices=["base", "baserejected"])
    parser.add_argument("--models", nargs="+", default=["cbramod", "labram", "reve", "luna"])
    parser.add_argument("--bids_root", default=None)
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--embedding_derivative_root", required=True)
    parser.add_argument(
        "--embeddings_config", default="configs/analyses/decoding/foundation_embeddings.yaml"
    )
    parser.add_argument("--n_draws", type=int, default=100)
    parser.add_argument("--n_repeats", type=int, default=3)
    parser.add_argument("--n_jobs", type=int, default=1)
    parser.add_argument(
        "--match",
        default=",".join(COVARIATES),
        help=f"Covariates the draws are matched on, comma-separated from {COVARIATES}, or "
        "'none' for random draws.",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    covariates = () if args.match == "none" else tuple(args.match.split(","))
    if unknown := set(covariates) - set(COVARIATES):
        parser.error(f"--match names unknown covariates {sorted(unknown)}.")
    logging.basicConfig(level=logging.INFO)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    blocks, meta = load_children(args)
    summary, draws = run(
        blocks, meta, args.n_draws, args.n_repeats, n_jobs=args.n_jobs, covariates=covariates
    )
    draws.to_csv(args.output_dir / "draws.csv", index=False)
    text = json.dumps(summary, indent=2)
    (args.output_dir / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
