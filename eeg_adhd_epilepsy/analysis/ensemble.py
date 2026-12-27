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
from pathlib import Path

import pandas as pd
from coco_pipe.decoding import unit_predictions

from eeg_adhd_epilepsy.analysis.utils.ensemble import (
    active_proba_columns,
    child_column,
    ensemble,
    evaluate,
)
from eeg_adhd_epilepsy.io.decoding import load_fit_predictions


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
    fits = {}
    for name, preds in load_fit_predictions(
        args.cohort_root, args.target, args.include, args.exclude
    ):
        ucol = "inference_unit" if "inference_unit" in preds.columns else child_column(preds)
        agg = unit_predictions(preds, unit=ucol, by=("fit", "Model"))
        fits[name] = pd.DataFrame(
            {
                "child": agg[ucol],
                "y": agg["y_true"],
                "score": agg[active_proba_columns(preds)[-1]],
            }
        )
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
