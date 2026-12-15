"""Readers and writers for derived decoding tables, score matrices, and cohort counts.

Each derived file type has one reader next to its writer in a single schema. No written
output contains child or patient identifiers.
"""

from __future__ import annotations

import glob
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from coco_pipe.io import read_json

from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL

__all__ = [
    "DecodingFigureConfig",
    "load_figure_config",
    "read_analysis_summaries",
    "read_chance_summary",
    "read_child_scores",
    "read_cohort_counts",
    "read_schematic_counts",
    "read_score_matrix",
    "write_analysis_summaries",
    "write_chance_summary",
    "write_figure_numbers",
    "write_score_matrix",
]

_IDENTIFIER_COLUMNS: frozenset[str] = frozenset(
    {
        "participant_id",
        "subject_id",
        "patient_id",
        "child_id",
        "pid",
        "pid_hash",
        "subject",
        "study_id",
    }
)


@dataclass(frozen=True)
class DecodingFigureConfig:
    """Paths and display parameters loaded from a YAML figure configuration."""

    analysis_summary_glob: str
    chance_summary_parquet: Path
    upset_counts_csv: Path
    upset_totals_json: Path
    exclusion_counts_json: Path
    cohort_covariates_json: Path
    histogram_meta_json: Path
    fits_parquet: Path
    feature_summary_parquet: Path
    classical_config_yaml: Path
    output_dir: Path
    figure_stem: str
    numbers_csv: Path
    write_fair_twin: bool = False
    fair_twin_stem: str = "decoding_cohort_fair"
    window_seconds: int = 10
    coverage_fraction: float = 0.80
    n_shuffles: int = 1000


def _assert_no_identifiers(columns: Sequence[str], context: str) -> None:
    found = sorted({str(c).lower() for c in columns} & _IDENTIFIER_COLUMNS)
    if found:
        raise ValueError(f"Identifier columns {found} are not permitted in {context}.")


def _resolve(base: Path, raw: str) -> Path:
    path = Path(str(raw)).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_figure_config(config_path: Path | str) -> DecodingFigureConfig:
    """Load paths and parameters for ``eeg-decoding-figure`` from YAML."""
    cfg_file = Path(config_path).expanduser().resolve()
    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    base = cfg_file.parent
    paths, params, outputs = raw["paths"], raw.get("parameters", {}), raw["outputs"]
    summary_raw = str(paths["analysis_summary_glob"])
    summary_glob = (
        summary_raw if Path(summary_raw).is_absolute() else str((base / summary_raw).resolve())
    )
    out_dir = _resolve(base, outputs["output_dir"])
    stem = str(outputs.get("figure_stem", "decoding_cohort_summary"))
    numbers = (
        _resolve(base, outputs["numbers_csv"])
        if outputs.get("numbers_csv")
        else out_dir / f"{stem}_numbers.csv"
    )
    return DecodingFigureConfig(
        analysis_summary_glob=summary_glob,
        chance_summary_parquet=_resolve(base, paths["chance_summary_parquet"]),
        upset_counts_csv=_resolve(base, paths["upset_counts_csv"]),
        upset_totals_json=_resolve(base, paths["upset_totals_json"]),
        exclusion_counts_json=_resolve(base, paths["exclusion_counts_json"]),
        cohort_covariates_json=_resolve(base, paths["cohort_covariates_json"]),
        histogram_meta_json=_resolve(base, paths["histogram_meta_json"]),
        fits_parquet=_resolve(base, paths["fits_parquet"]),
        feature_summary_parquet=_resolve(base, paths["feature_summary_parquet"]),
        classical_config_yaml=_resolve(base, paths["classical_config_yaml"]),
        output_dir=out_dir,
        figure_stem=stem,
        numbers_csv=numbers,
        write_fair_twin=bool(outputs.get("write_fair_twin", False)),
        fair_twin_stem=str(outputs.get("fair_twin_stem", f"{stem}_fair")),
        window_seconds=int(params.get("window_seconds", 10)),
        coverage_fraction=float(params.get("coverage_fraction", 0.80)),
        n_shuffles=int(params.get("n_shuffles", 1000)),
    )


def read_score_matrix(npz_path: Path, meta_path: Path) -> tuple[xr.DataArray, pd.DataFrame]:
    """Read an anonymous per-child score matrix as an ``xarray.DataArray`` and its metadata."""
    with np.load(npz_path) as data:
        scores = np.asarray(data["S"], dtype=np.float64)
        coords: dict[str, Any] = {"y": ("child", np.asarray(data["y"], dtype=np.int8))}
        if MATCH_PAIR_COL in data:
            coords[MATCH_PAIR_COL] = ("child", np.asarray(data[MATCH_PAIR_COL]))
    return xr.DataArray(scores, dims=("analysis", "child"), coords=coords), pd.read_parquet(
        meta_path
    )


def write_score_matrix(
    scores: xr.DataArray,
    metadata: pd.DataFrame,
    npz_path: Path,
    meta_path: Path,
) -> tuple[Path, Path]:
    """Write an anonymous per-child score matrix and its analysis metadata parquet."""
    _assert_no_identifiers(metadata.columns, str(meta_path))
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "S": np.asarray(scores.to_numpy(), dtype=np.float64),
        "y": np.asarray(scores.coords["y"], dtype=np.int8),
    }
    if MATCH_PAIR_COL in scores.coords:
        payload[MATCH_PAIR_COL] = np.asarray(scores.coords[MATCH_PAIR_COL])
    np.savez_compressed(npz_path, **payload)
    metadata.to_parquet(meta_path, index=False)
    return npz_path, meta_path


def read_analysis_summaries(summary_glob: str | Path) -> pd.DataFrame:
    """Read one or more analysis-summary parquet shards."""
    pattern = str(summary_glob)
    files = sorted(Path(p) for p in glob.glob(pattern))
    if not files and Path(pattern).is_file():
        files = [Path(pattern)]
    if not files:
        raise FileNotFoundError(f"No analysis summary parquet files matched: {pattern}")
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def write_analysis_summaries(frame: pd.DataFrame, output_path: Path) -> Path:
    """Write an analysis-summary parquet table without identifiers."""
    _assert_no_identifiers(frame.columns, str(output_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False)
    return output_path


def read_chance_summary(path: Path) -> pd.DataFrame:
    """Read a chance-band and five-part fair-score summary parquet table."""
    frame = pd.read_parquet(path)
    frame["matched"] = frame["matched"].astype(bool)
    return frame


def write_chance_summary(frame: pd.DataFrame, output_path: Path) -> Path:
    """Write a chance-band and five-part fair-score summary parquet table."""
    _assert_no_identifiers(frame.columns, str(output_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False)
    return output_path


def read_cohort_counts(
    config: DecodingFigureConfig, *, unit: str = "unique_children"
) -> dict[str, Any]:
    """Read cohort exclusion counts, covariate breakdowns, and UpSet combination counts."""
    excl = read_json(config.exclusion_counts_json)
    cov = read_json(config.cohort_covariates_json)
    totals = read_json(config.upset_totals_json)
    raw_total = int(excl["raw_total_children"])
    analysed_total = int(sum(int(g["n_children"]) for g in cov["analysed_groups"]))

    upset = pd.read_csv(config.upset_counts_csv)
    _assert_no_identifiers(upset.columns, str(config.upset_counts_csv))
    if "unit" in upset.columns:
        upset = upset.loc[upset["unit"].astype(str).str.strip() == unit].copy()
    for col in ("adhd", "epilepsy", "autism", "count"):
        upset[col] = pd.to_numeric(upset[col], errors="raise").astype(int)
    upset["adhd_med"] = upset["adhd_med"].astype(str).str.strip().str.lower()
    upset = (
        upset.groupby(["adhd", "epilepsy", "autism", "adhd_med"], as_index=False)["count"]
        .sum()
        .query("count > 0")
        .sort_values(
            by=["count", "adhd", "epilepsy", "autism", "adhd_med"],
            ascending=[False, False, True, True, True],
        )
        .reset_index(drop=True)
    )
    summary = cov["cohort_summary"]
    return {
        "raw_total": raw_total,
        "analysed_total": analysed_total,
        "excluded_total": raw_total - analysed_total,
        "cohort_total": int(totals.get(f"n_{unit}", upset["count"].sum())),
        "upset": upset,
        "adhd": dict(summary["adhd"]),
        "non_adhd": dict(summary["non_adhd"]),
        "all": dict(summary["all"]),
        "sources": {
            "exclusion": str(config.exclusion_counts_json),
            "covariates": str(config.cohort_covariates_json),
            "upset": str(config.upset_counts_csv),
        },
    }


def read_child_scores(meta_json_path: Path) -> dict[str, dict[str, Any]]:
    """Read anonymous per-child score CSVs and metadata for histogram panels."""
    meta = read_json(meta_json_path)
    out: dict[str, dict[str, Any]] = {}
    for key, info in meta.items():
        csv_path = meta_json_path.parent / str(info["scores_csv"])
        frame = pd.read_csv(csv_path)
        _assert_no_identifiers(frame.columns, str(csv_path))
        out[str(key)] = {
            **dict(info),
            "labels": frame["y"].to_numpy(dtype=int),
            "scores": frame["score"].to_numpy(dtype=float),
            "source_file": str(csv_path),
        }
    return out


def read_schematic_counts(config: DecodingFigureConfig, n_target_analyses: int) -> dict[str, Any]:
    """Read programmatic descriptor, model, and CV counts for the workflow schematic."""
    fits = pd.read_parquet(
        config.fits_parquet,
        columns=["status", "kind", "scope", "model", "analysis_mode", "subfamily", "unit_name"],
    )
    succ = fits.loc[fits["status"] == "success"]
    sensors = sorted(
        str(u) for u in succ.loc[succ["analysis_mode"] == "sensor", "unit_name"].dropna().unique()
    )
    descriptors = sorted(
        str(u)
        for u in succ.loc[succ["analysis_mode"] == "descriptor", "unit_name"].dropna().unique()
    )
    fi = pd.read_parquet(config.feature_summary_parquet)
    base_q = (
        "cohort == 'pooled_01_all_subjects_total' and scope == 'EC_baseline' "
        "and variant == 'base' and selection_mode == 'baseline' and model == 'logreg'"
    )
    ep = fi.query(f"representation == 'epoch' and {base_q}").drop_duplicates("base_code")
    rec = fi.query(f"representation == 'recording' and {base_q}").drop_duplicates("base_code")
    cfg = yaml.safe_load(config.classical_config_yaml.read_text(encoding="utf-8"))
    return {
        "n_eye_states": len([s for s in succ["scope"].dropna().unique() if str(s) != "pooled"]),
        "n_electrodes": len(sensors),
        "window_seconds": config.window_seconds,
        "n_feature_types": len(descriptors),
        "n_subfamilies": int(succ.loc[succ["analysis_mode"] == "subfamily", "subfamily"].nunique()),
        "n_window_features": int(ep["n_raw_features_in_type"].sum()),
        "n_recording_features": int(rec["n_raw_features_in_type"].sum()),
        "n_analyses_total": int(len(succ)),
        "n_target_analyses": int(n_target_analyses),
        "n_analysis_kinds": int(succ.loc[succ["kind"] == "descriptors", "analysis_mode"].nunique()),
        "n_models": int(succ["model"].nunique()),
        "n_cv_folds": int(cfg["cv"]["n_splits"]),
        "coverage_fraction": config.coverage_fraction,
        "n_shuffles": config.n_shuffles,
        "source_file": str(config.fits_parquet),
    }


def write_figure_numbers(records: Sequence[Mapping[str, Any]], output_path: Path) -> Path:
    """Write plotted figure numbers to CSV after checking for identifier columns."""
    frame = pd.DataFrame(records)
    _assert_no_identifiers(frame.columns, str(output_path))
    cols = ["panel"] + [c for c in frame.columns if c != "panel"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame[cols].to_csv(output_path, index=False)
    return output_path
