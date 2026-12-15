"""Readers and writers for derived decoding tables, score matrices, and cohort counts.

Each derived file type has one reader next to its writer in one schema. No written
output contains child or patient identifiers.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from coco_pipe.io import read_json

from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL

__all__ = [
    "load_figure_config",
    "read_analysis_summaries",
    "read_chance_summary",
    "read_cohort_counts",
    "read_histogram_data",
    "read_schematic_counts",
    "read_score_matrix",
    "write_analysis_summaries",
    "write_chance_summary",
    "write_cohort_counts",
    "write_figure_numbers",
    "write_histogram_data",
    "write_schematic_counts",
    "write_score_matrix",
]

_ID_COLS: frozenset[str] = frozenset(
    {
        "participant_id",
        "subject_id",
        "patient_id",
        "patient_group_id",
        "child_id",
        "pid",
        "pid_hash",
        "subject",
        "study_id",
    }
)

_DEFAULTS: dict[str, dict[str, Any]] = {
    "figure": {"width_mm": 183.0, "height_mm": 204.0},
    "parameters": {"window_seconds": 10, "coverage_fraction": 0.80, "n_shuffles": 1000},
    "outputs": {"figure_stem": "decoding_summary", "write_fair_twin": False},
}


def _assert_no_identifiers(keys: Sequence[str], context: str) -> None:
    found = sorted({str(k).lower() for k in keys} & _ID_COLS)
    if found:
        raise ValueError(f"Identifier columns {found} are not permitted in {context}.")


def _resolve(base: Path, raw: str | Path) -> Path:
    path = Path(str(raw)).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _write_json(payload: Mapping[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _write_parquet(frame: pd.DataFrame, path: Path) -> Path:
    _assert_no_identifiers(frame.columns, str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def load_figure_config(config_path: Path | str) -> dict[str, Any]:
    """Load figure layout, panel definitions, and derived-table paths from YAML."""
    cfg_file = Path(config_path).expanduser().resolve()
    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    base = cfg_file.parent
    raw_out = {**_DEFAULTS["outputs"], **raw.get("outputs", {})}
    out_dir = _resolve(base, raw_out["output_dir"])
    stem = str(raw_out["figure_stem"])
    nums = raw_out.get("numbers_csv")
    return {
        "config_path": cfg_file,
        "paths": {k: _resolve(base, v) for k, v in raw.get("paths", {}).items() if v is not None},
        "figure": {**_DEFAULTS["figure"], **raw.get("figure", {})},
        "parameters": {**_DEFAULTS["parameters"], **raw.get("parameters", {})},
        "outputs": {
            "output_dir": out_dir,
            "figure_stem": stem,
            "numbers_csv": _resolve(base, nums) if nums else out_dir / f"{stem}_numbers.csv",
            "write_fair_twin": bool(raw_out["write_fair_twin"]),
            "fair_twin_stem": str(raw_out.get("fair_twin_stem") or f"{stem}_fair"),
        },
        "panels": list(raw.get("panels", [])),
    }


def read_score_matrix(npz_path: Path, meta_path: Path) -> tuple[xr.DataArray, pd.DataFrame]:
    """Read an anonymous per-child score matrix as an ``xarray.DataArray`` and its metadata."""
    with np.load(npz_path) as data:
        coords: dict[str, Any] = {"y": ("child", np.asarray(data["y"], dtype=np.int8))}
        if MATCH_PAIR_COL in data:
            coords[MATCH_PAIR_COL] = ("child", np.asarray(data[MATCH_PAIR_COL]))
        scores = xr.DataArray(
            np.asarray(data["S"], dtype=np.float64), dims=("analysis", "child"), coords=coords
        )
    return scores, pd.read_parquet(meta_path)


def write_score_matrix(
    scores: xr.DataArray, metadata: pd.DataFrame, npz_path: Path, meta_path: Path
) -> tuple[Path, Path]:
    """Write an anonymous per-child score matrix and its analysis metadata parquet."""
    _write_parquet(metadata, meta_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "S": np.asarray(scores.to_numpy(), dtype=np.float64),
        "y": np.asarray(scores.coords["y"], dtype=np.int8),
    }
    if MATCH_PAIR_COL in scores.coords:
        payload[MATCH_PAIR_COL] = np.asarray(scores.coords[MATCH_PAIR_COL])
    np.savez_compressed(npz_path, **payload)
    return npz_path, meta_path


def read_analysis_summaries(path: Path) -> pd.DataFrame:
    """Read the per-analysis decoding summary parquet table."""
    return pd.read_parquet(path)


def write_analysis_summaries(frame: pd.DataFrame, output_path: Path) -> Path:
    """Write the per-analysis decoding summary parquet table without identifiers."""
    return _write_parquet(frame, output_path)


def read_chance_summary(path: Path) -> pd.DataFrame:
    """Read the chance-band and five-part fair-score summary parquet table."""
    frame = pd.read_parquet(path)
    frame["matched"] = frame["matched"].astype(bool)
    return frame


def write_chance_summary(frame: pd.DataFrame, output_path: Path) -> Path:
    """Write the chance-band and five-part fair-score summary parquet table."""
    return _write_parquet(frame, output_path)


def read_cohort_counts(path: Path) -> dict[str, Any]:
    """Read cohort exclusion counts, covariate breakdowns, and UpSet overlap counts."""
    raw = read_json(path)
    upset = pd.DataFrame(raw["upset"])
    _assert_no_identifiers(upset.columns, str(path))
    return {**raw, "upset": upset, "source_file": str(path)}


def write_cohort_counts(cohort: Mapping[str, Any], output_path: Path) -> Path:
    """Write cohort counts and UpSet overlap combinations without identifiers."""
    upset = cohort["upset"]
    rows = upset.to_dict("records") if isinstance(upset, pd.DataFrame) else list(upset)
    if rows:
        _assert_no_identifiers(list(rows[0].keys()), str(output_path))
    payload = {k: v for k, v in cohort.items() if k not in {"upset", "source_file"}}
    return _write_json({**payload, "upset": rows}, output_path)


def read_histogram_data(path: Path) -> dict[str, dict[str, Any]]:
    """Read anonymous per-child score distributions and precomputed histogram summaries."""
    out: dict[str, dict[str, Any]] = {}
    for key, info in read_json(path).items():
        _assert_no_identifiers(list(info.keys()), str(path))
        out[str(key)] = {
            **info,
            "labels": np.asarray(info["labels"], dtype=int),
            "scores": np.asarray(info["scores"], dtype=float),
            "source_file": str(path),
        }
    return out


def write_histogram_data(histograms: Mapping[str, Mapping[str, Any]], output_path: Path) -> Path:
    """Write anonymous per-child score distributions and precomputed histogram summaries."""
    payload: dict[str, dict[str, Any]] = {}
    for key, info in histograms.items():
        _assert_no_identifiers(list(info.keys()), str(output_path))
        payload[str(key)] = {
            **{k: v for k, v in info.items() if k != "source_file"},
            "labels": [int(v) for v in info["labels"]],
            "scores": [float(v) for v in info["scores"]],
        }
    return _write_json(payload, output_path)


def read_schematic_counts(path: Path) -> dict[str, Any]:
    """Read precomputed descriptor, model, and CV counts for the workflow schematic."""
    return {**read_json(path), "source_file": str(path)}


def write_schematic_counts(counts: Mapping[str, Any], output_path: Path) -> Path:
    """Write precomputed descriptor, model, and CV counts for the workflow schematic."""
    return _write_json({k: v for k, v in counts.items() if k != "source_file"}, output_path)


def write_figure_numbers(frame: pd.DataFrame, output_path: Path) -> Path:
    """Write the figure numbers table to CSV after checking for identifier columns."""
    _assert_no_identifiers(frame.columns, str(output_path))
    cols = (
        ["panel", *(c for c in frame.columns if c != "panel")]
        if "panel" in frame
        else list(frame.columns)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame[cols].to_csv(output_path, index=False)
    return output_path
