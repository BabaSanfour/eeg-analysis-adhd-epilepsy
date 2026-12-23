"""Extract fit inventories and child-level per-cell predictions from completed decoding sweeps."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from itertools import groupby
from pathlib import Path

import pandas as pd
from coco_pipe.decoding import read_sweep

from eeg_adhd_epilepsy.analysis.utils.ensemble import active_proba_columns, child_unit_predictions
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = ["extract_decoding_runs"]

FIT_COLS = (
    "fit scope target analysis_mode unit_name selection_mode reduction_mode model status"
).split()
OPT_COLS = ("subfamily", "reason")
OUT_COLS = ["variant", "cohort", "matched", "kind", "representation", *FIT_COLS, *OPT_COLS]


def _child_predictions(part: pd.DataFrame, fit: str, model: str, matched: bool) -> pd.DataFrame:
    child_col, pair_col = ("Group_id", "match_pair") if matched else ("group_id", "group_id")
    work = part.assign(Group_id=part[child_col].astype(str), Group=part[pair_col].astype(str))
    proba, units = active_proba_columns(work), child_unit_predictions(work)
    group_map = work.groupby(work["inference_unit"].astype(str), sort=False)["Group"].first()
    unit_keys = units["unit_key"].astype(str)
    return pd.DataFrame(
        {
            "fit": fit,
            "Model": model,
            "Group": unit_keys.map(group_map).to_numpy(),
            "Group_id": units["child"].astype(str).to_numpy(),
            "inference_unit": unit_keys.to_numpy(),
            "y_true": units["y"].to_numpy(),
            **{col: units[col].to_numpy(float) for col in proba},
        }
    )


def extract_decoding_runs(
    config_path: str | Path, results_root: str | Path, output_dir: str | Path
) -> Path:
    """Extract ``fits.parquet`` and per-cell ``predictions/*.parquet`` from completed sweeps."""
    cfg = load_yaml_config(Path(config_path).expanduser().resolve())
    root = Path(results_root).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve()

    runs = [
        (str(variant), str(kind), run_dir)
        for variant, folder in cfg["variants"].items()
        for kind in cfg["kinds"]
        for run_dir in sorted((root / folder).glob(f"*/{kind}_cfg-*"))
    ]
    for _, _, run_dir in runs:
        if not ((run_dir / "_SUCCESS").exists() or (run_dir / "_PARTIAL").exists()):
            raise FileNotFoundError(run_dir)

    frames: list[pd.DataFrame] = []
    by_cohort = sorted(runs, key=lambda item: (item[2].parent.name, item[0], item[2].name))
    for cohort_dir, cohort_runs in groupby(by_cohort, key=lambda item: item[2].parent.name):
        matched = cohort_dir.endswith("_matched")
        cohort, tag = cohort_dir.removesuffix("_matched"), "matched" if matched else "unmatched"
        cells: dict[tuple[str, str, str], list[pd.DataFrame]] = {}

        for variant, kind, run_dir in cohort_runs:
            sweep = read_sweep(run_dir)
            results = sweep.results
            rep = str(load_yaml_config(run_dir / "config_used.yaml")["representation"])
            prefix = f"{variant}__{tag}__{cohort}__{run_dir.name}"

            opt = {c: results[c] if c in results.columns else None for c in OPT_COLS}
            q_fit = results["fit"].map(lambda f: f"{prefix}__{f}" if pd.notna(f) else None)
            fit_df = results[FIT_COLS].assign(
                fit=q_fit,
                variant=variant,
                cohort=cohort,
                matched=matched,
                kind=kind,
                representation=rep,
                **opt,
            )
            frames.append(fit_df)

            succ = results.loc[results["status"] == "success"]
            if succ.empty:
                continue
            fit_meta = {
                (str(r.fit), str(r.model)): (f"{prefix}__{r.fit}", str(r.target), str(r.scope))
                for r in succ.itertuples(index=False)
            }
            groups = sweep.predictions(succ).groupby(["fit", "Model"], sort=False)
            for key, (qfit, target, scope) in fit_meta.items():
                cells.setdefault((target, scope, kind), []).append(
                    _child_predictions(groups.get_group(key), qfit, key[1], matched)
                )

        for (target, scope, kind), parts in sorted(cells.items()):
            path = out_dir / "predictions" / f"{cohort}__{target}__{tag}__{scope}__{kind}.parquet"
            write_table(pd.concat(parts, ignore_index=True), path)

    fits = pd.concat(frames, ignore_index=True)
    return write_table(fits[OUT_COLS], out_dir / "fits.parquet")


def cli(argv: Sequence[str] | None = None) -> Path:
    """Console entry point registered as ``eeg-decoding-extract``."""
    parser = argparse.ArgumentParser(description="Extract decoding fits and child predictions.")
    for flag in ("--config", "--results-root", "--output-dir"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args(argv)
    return extract_decoding_runs(args.config, args.results_root, args.output_dir)


if __name__ == "__main__":
    cli()
