"""Generic readers and writers for derived decoding figure tables and configs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from coco_pipe.io import read_json

from eeg_adhd_epilepsy.analysis.dataset import MATCH_PAIR_COL

__all__ = ["load_figure_config", "read_table", "write_table"]

_ID_COLS = frozenset(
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


def _assert_no_identifiers(keys: Sequence[str], context: str) -> None:
    if found := sorted({str(k).lower() for k in keys} & _ID_COLS):
        raise ValueError(f"Identifier columns {found} are not permitted in {context}.")


def _resolve(base: Path, raw: str | Path) -> Path:
    path = Path(str(raw)).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_figure_config(config_path: Path | str) -> dict[str, Any]:
    """Load figure layout, panel specs, and derived-table paths from YAML."""
    cfg_file = Path(config_path).expanduser().resolve()
    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    base = cfg_file.parent
    raw_out = {
        "figure_stem": "decoding_summary",
        "write_fair_twin": False,
        **raw.get("outputs", {}),
    }
    out_dir, stem = _resolve(base, raw_out["output_dir"]), str(raw_out["figure_stem"])
    nums = raw_out.get("numbers_csv")
    return {
        "config_path": cfg_file,
        "paths": {k: _resolve(base, v) for k, v in raw.get("paths", {}).items() if v is not None},
        "figure": {"width_mm": 183.0, "height_mm": 204.0, **raw.get("figure", {})},
        "parameters": {
            "window_seconds": 10,
            "coverage_fraction": 0.80,
            "n_shuffles": 1000,
            **raw.get("parameters", {}),
        },
        "outputs": {
            "output_dir": out_dir,
            "figure_stem": stem,
            "numbers_csv": _resolve(base, nums) if nums else out_dir / f"{stem}_numbers.csv",
            "write_fair_twin": bool(raw_out["write_fair_twin"]),
            "fair_twin_stem": str(raw_out.get("fair_twin_stem") or f"{stem}_fair"),
        },
        "panels": list(raw.get("panels", [])),
    }


def read_table(name: str, path: Path) -> Any:
    """Read a derived decoding table keyed by config output ``name``."""
    p = Path(path)
    if name == "score_matrix":
        with np.load(p) as data:
            coords: dict[str, Any] = {"y": ("child", np.asarray(data["y"], dtype=np.int8))}
            if MATCH_PAIR_COL in data:
                coords[MATCH_PAIR_COL] = ("child", np.asarray(data[MATCH_PAIR_COL]))
            arr = np.asarray(data["S"], dtype=np.float64)
            scores = xr.DataArray(arr, dims=("analysis", "child"), coords=coords)
        return scores, pd.read_parquet(p.with_name(f"{p.stem}_meta.parquet"))
    if name in ("analysis_summaries", "chance_summary"):
        frame = pd.read_parquet(p)
        if name == "chance_summary" and "matched" in frame:
            frame["matched"] = frame["matched"].astype(bool)
        return frame
    if name == "cohort_counts":
        raw = read_json(p)
        upset = pd.DataFrame(raw["upset"])
        _assert_no_identifiers(upset.columns, str(p))
        return {**raw, "upset": upset, "source_file": str(p)}
    if name == "histogram_data":
        out = {}
        for k, info in read_json(p).items():
            _assert_no_identifiers(list(info), str(p))
            labels = np.asarray(info["labels"], dtype=int)
            vals = np.asarray(info["scores"], dtype=float)
            out[str(k)] = {**info, "labels": labels, "scores": vals, "source_file": str(p)}
        return out
    if name == "schematic_counts":
        return {**read_json(p), "source_file": str(p)}
    raise ValueError(f"Unknown table name: {name!r}")


def write_table(name: str, data: Any, path: Path) -> Path:
    """Write a derived decoding table keyed by config output ``name`` after checking for IDs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if name == "score_matrix":
        scores, meta = data
        _assert_no_identifiers(meta.columns, str(p))
        meta.to_parquet(p.with_name(f"{p.stem}_meta.parquet"), index=False)
        payload = {
            "S": np.asarray(scores.to_numpy(), np.float64),
            "y": np.asarray(scores.coords["y"], np.int8),
        }
        if MATCH_PAIR_COL in scores.coords:
            payload[MATCH_PAIR_COL] = np.asarray(scores.coords[MATCH_PAIR_COL])
        np.savez_compressed(p, **payload)
        return p
    if name in ("analysis_summaries", "chance_summary"):
        _assert_no_identifiers(data.columns, str(p))
        data.to_parquet(p, index=False)
        return p
    if name == "figure_numbers":
        _assert_no_identifiers(data.columns, str(p))
        cols = ["panel", *(c for c in data.columns if c != "panel")] if "panel" in data else None
        (data[cols] if cols else data).to_csv(p, index=False)
        return p
    if name == "cohort_counts":
        u = data["upset"]
        rows = u.to_dict("records") if isinstance(u, pd.DataFrame) else list(u)
        if rows:
            _assert_no_identifiers(list(rows[0]), str(p))
        payload = {k: v for k, v in data.items() if k not in {"upset", "source_file"}}
        payload["upset"] = rows
    elif name == "histogram_data":
        payload = {}
        for k, info in data.items():
            _assert_no_identifiers(list(info), str(p))
            clean = {x: v for x, v in info.items() if x != "source_file"}
            clean["labels"] = [int(v) for v in info["labels"]]
            clean["scores"] = [float(v) for v in info["scores"]]
            payload[k] = clean
    elif name == "schematic_counts":
        payload = {k: v for k, v in data.items() if k != "source_file"}
    else:
        raise ValueError(f"Unknown table name: {name!r}")
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return p
