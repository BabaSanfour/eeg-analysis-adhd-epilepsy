#!/usr/bin/env python3
"""Child-level ensemble of saved decoding fits.

Every fit of a decoding run saves out-of-fold predictions: each child is predicted by a
model that never trained on it. This averages those predictions per child over fits
(models, train modes, conditions), with a fixed rule and no selection, so the ensemble is
out-of-fold too:

1. per fit, a child's score is its mean positive-class probability over its rows (epochs or
   recordings), and the scores are ranked (0-1) so fits with different calibration weigh
   the same;
2. a child's ensemble score is the mean of its ranks over the fits that predicted it.

It is scored on children, the unit of a diagnosis: the AUC (threshold-free) with a label
permutation p-value and a bootstrap interval, and the balanced accuracy of a split at the
median score. Runs are found as ``<run>/runs/sweep_runs.json`` under a cohort's decoding
folder and read via :func:`coco_pipe.decoding.read_sweep`; ``--include`` / ``--exclude``
filter their ``<run>/<fit>`` paths.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import pandas as pd
from coco_pipe.decoding import read_sweep

from eeg_adhd_epilepsy.analysis.utils.ensemble import child_scores, ensemble, evaluate

logger = logging.getLogger(__name__)


def load_fits(
    cohort_root: Path, target: str, include: str | None = None, exclude: str | None = None
) -> dict[str, pd.DataFrame]:
    """:func:`child_scores` of every saved fit of ``target`` under ``cohort_root`` whose last
    run succeeded (a failed unit is skipped with its reason)."""
    fits = {}
    for runs_path in sorted(Path(cohort_root).glob("*/runs/sweep_runs.json")):
        sweep = read_sweep(runs_path.parent.parent)
        if sweep.results.empty or "fit" not in sweep.results.columns:
            continue
        selected: dict[str, str] = {}
        for fit, rows in sweep.results.groupby("fit"):
            fit_id = str(fit)
            name = f"{sweep.root.name}/{fit_id}"
            if f"_{target}_" not in Path(fit_id).name:
                continue
            if (include and not re.search(include, name)) or (exclude and re.search(exclude, name)):
                continue
            failed = rows[rows["status"] != "success"]
            if not failed.empty:
                logger.warning("%s skipped: %s", name, failed["reason"].iloc[0])
                continue
            selected[fit_id] = name
        if not selected:
            continue
        preds = sweep.predictions(sweep.results[sweep.results["fit"].astype(str).isin(selected)])
        if preds.empty:
            continue
        for fit_id, fit_preds in preds.groupby(preds["fit"].astype(str), sort=True):
            # probability columns of classes this fit lacks are empty (other fits fill them)
            fits[selected[fit_id]] = child_scores(fit_preds.dropna(axis=1, how="all"))
    return fits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--cohort_root",
        required=True,
        type=Path,
        help="A cohort's decoding folder, e.g. results/decoding_base/<dataset_name>.",
    )
    parser.add_argument("--target", required=True, help="Eval name, e.g. med_adhd_vs_ctrl.")
    parser.add_argument("--include", help="Regex a fit path must match (<run>/<fit>).")
    parser.add_argument("--exclude", help="Regex a fit path must not match.")
    parser.add_argument("--n_permutations", type=int, default=2000)
    parser.add_argument("--output", type=Path, help="JSON summary (with the fit list).")
    args = parser.parse_args()
    fits = load_fits(args.cohort_root, args.target, args.include, args.exclude)
    if not fits:
        parser.error("No saved fit matches.")
    summary = {**evaluate(ensemble(fits), n_permutations=args.n_permutations), "fits": sorted(fits)}
    text = json.dumps(summary, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
