"""Prepare data tables from finished decoding runs; computes no statistics."""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
from coco_pipe.decoding import proba_columns, read_sweep
from coco_pipe.report.decoding_sweep import collect_comparison_runs

from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

OUT_COLS = (
    "variant cohort matched kind representation fit scope target analysis_mode unit_name "
    "selection_mode reduction_mode model status subfamily reason"
).split()
PRED_COLS = ["fit", "Model", "Group", "Group_id", "inference_unit", "y_true"]


def extract_decoding_runs(
    config_path: str | Path, results_root: str | Path, output_dir: str | Path
) -> Path:
    """Extract ``fits.parquet`` and per-cell ``predictions/*.parquet`` from completed sweeps."""
    cfg = load_yaml_config(Path(config_path).expanduser().resolve())
    out_dir = Path(output_dir).expanduser().resolve()
    runs = [
        (str(v), str(k), d)
        for v, folder in cfg["variants"].items()
        for k in cfg["kinds"]
        for d in (Path(results_root).expanduser().resolve() / folder).glob(f"*/{k}_cfg-*")
    ]
    runs.sort(key=lambda r: (r[2].parent.name, r[0], r[2].name))
    for _, _, run_dir in runs:
        if not ((run_dir / "_SUCCESS").exists() or (run_dir / "_PARTIAL").exists()):
            raise FileNotFoundError(run_dir)
    cols = {
        "cohort": lambda _, r: r.parent.name.removesuffix("_matched"),
        "matched": lambda _, r: r.parent.name.endswith("_matched"),
        "representation": lambda _, r: load_yaml_config(r / "config_used.yaml")["representation"],
    }
    fits = collect_comparison_runs(
        {"roots": [d], "columns": {"variant": v, "kind": k, **cols}} for v, k, d in runs
    )
    tags = fits["matched"].map({True: "matched", False: "unmatched"})
    pre = fits["variant"] + "__" + tags + "__" + fits["cohort"] + "__" + fits["comparison_space"]
    for (cohort, matched), cf in fits.groupby(["cohort", "matched"], sort=False):
        tag = "matched" if matched else "unmatched"
        child_col, pair_col = ("Group_id", "match_pair") if matched else ("group_id", "group_id")
        cells: defaultdict[tuple[str, str, str], list[pd.DataFrame]] = defaultdict(list)
        for run_dir, succ in cf[cf["status"] == "success"].groupby("source_run", sort=False):
            up = read_sweep(run_dir).unit_predictions(succ, keep=(child_col, pair_col))
            groups = up.groupby([up["fit"].astype(str), up["Model"].astype(str)], sort=False)
            p, kind = pre.loc[succ.index[0]], str(succ["kind"].iat[0])
            for r in succ.itertuples(index=False):
                part = groups.get_group((str(r.fit), str(r.model)))
                cells[str(r.target), str(r.scope), kind].append(part.assign(fit=f"{p}__{r.fit}"))
        for (target, scope, kind), parts in sorted(cells.items()):
            df = pd.concat(parts, ignore_index=True)
            proba = [c for c in proba_columns(df.columns) if df[c].notna().any()]
            df["Group"], df["Group_id"] = df[pair_col].astype(str), df[child_col].astype(str)
            df["inference_unit"] = df["inference_unit"].astype(str)
            df[proba] = df[proba].astype(float)
            name = f"{cohort}__{target}__{tag}__{scope}__{kind}.parquet"
            write_table(df[[*PRED_COLS, *proba]], out_dir / "predictions" / name)
    fits["fit"] = fits["fit"].where(fits["fit"].isna(), pre + "__" + fits["fit"].astype(str))
    return write_table(fits.reindex(columns=OUT_COLS), out_dir / "fits.parquet")


def cli(argv: list[str] | None = None) -> Path:
    """Console entry point registered as ``eeg-decoding-extract``."""
    parser = argparse.ArgumentParser(description="Extract decoding fits and child predictions.")
    for flag in ("--config", "--results-root", "--output-dir"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args(argv)
    return extract_decoding_runs(args.config, args.results_root, args.output_dir)


if __name__ == "__main__":
    cli()
