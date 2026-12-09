"""Build consolidated 8 s Universal Brain Model epochs from continuous preprocessed FIF files.

Preprocesses each continuous ``desc-base_eeg.fif`` recording identically to
``universal-brain-base``'s ``EegExtractor`` (notch 50/60 Hz, band-pass 0.1-75 Hz,
200 Hz, per-recording channel-wise RobustScaler, clamp +/-20), extracts 8 s windows
for ``EO_baseline`` and ``EC_baseline`` under both ``base`` and ``baserejected``
variants, and writes one consolidated ``.joblib`` file per ``(desc, condition)`` into
an isolated output directory (without modifying ``BIDS/derivatives/preproc``).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mne
import numpy as np
from coco_pipe.io import DataContainer
from joblib import Parallel, delayed
from mne_bids import get_entities_from_fname

from eeg_adhd_epilepsy.analysis.dataset import ubm_consolidated_epochs_path
from eeg_adhd_epilepsy.analysis.universal_brain_backend import (
    UNIVERSAL_BRAIN_CLAMP,
    UNIVERSAL_BRAIN_NOTCH_FREQS,
    UNIVERSAL_BRAIN_PASSBAND,
    UNIVERSAL_BRAIN_SEGMENT_DURATION,
    UNIVERSAL_BRAIN_SFREQ,
    epoch_preprocessed_raw_for_universal_brain,
    preprocess_raw_for_universal_brain,
    ubm_upstream_provenance,
)
from eeg_adhd_epilepsy.io.bids import DerivativeStage, bids_subject, get_derivative_root

LOGGER = logging.getLogger(__name__)


def stack_recording_payloads(
    payloads: Sequence[dict[str, Any]],
    *,
    preproc_root: Path,
    grid: str,
    window_offset_s: float,
    apply_highpass: bool,
    quantize_float16: bool,
) -> DataContainer:
    """Stack per-recording UBM epoch payloads into one ``DataContainer``."""
    valid = [p for p in payloads if p is not None]
    if not valid:
        raise ValueError("No valid UBM epochs were extracted from the recordings.")

    ch_names = valid[0]["ch_names"]
    sfreq = float(valid[0]["sfreq"])
    n_times = valid[0]["X"].shape[-1]

    arrays: list[np.ndarray] = []
    for item in valid:
        if item["ch_names"] != ch_names:
            if set(item["ch_names"]) != set(ch_names):
                raise ValueError(f"Channel mismatch: {item['ch_names']} != {ch_names}")
            order = [item["ch_names"].index(ch) for ch in ch_names]
            arrays.append(item["X"][:, order, :])
        else:
            arrays.append(item["X"])
        if abs(float(item["sfreq"]) - sfreq) > 1e-6:
            raise ValueError(f"sfreq mismatch: {item['sfreq']} != {sfreq}")
        if item["X"].shape[-1] != n_times:
            raise ValueError(f"n_times mismatch: {item['X'].shape[-1]} != {n_times}")

    X = np.concatenate(arrays, axis=0)
    coord_keys = (
        "obs",
        "epoch",
        "recording_id",
        "source",
        "bad_channels",
        "subject",
        "session",
        "task",
        "run",
        "condition",
    )
    coords: dict[str, np.ndarray] = {
        "channel": np.asarray(ch_names, dtype=object),
        "time": np.arange(n_times, dtype=np.float64) / sfreq,
    }
    for key in coord_keys:
        coords[key] = np.concatenate([item[key] for item in valid], axis=0)
    for optional in ("session", "run"):
        if not coords[optional].astype(bool).any():
            del coords[optional]

    return DataContainer(
        X=X,
        dims=("obs", "channel", "time"),
        coords=coords,
        ids=coords["obs"],
        meta={
            "sfreq": sfreq,
            "source": str(preproc_root),
            "units": {"eeg": "robust_scaled"},
            "ubm_preprocessed": True,
            "ubm_grid": grid,
            "ubm_window_offset_s": float(window_offset_s),
            "ubm_segment_duration_s": float(n_times / sfreq),
            "ubm_passband_hz": list(UNIVERSAL_BRAIN_PASSBAND),
            "ubm_apply_highpass": bool(apply_highpass),
            "ubm_notch_hz": list(UNIVERSAL_BRAIN_NOTCH_FREQS),
            "ubm_scaler": "RobustScaler",
            "ubm_clamp": float(UNIVERSAL_BRAIN_CLAMP),
            "ubm_quantize_float16": bool(quantize_float16),
            "ubm_channel_order": list(ch_names),
            **ubm_upstream_provenance(),
        },
    )


def _process_one_for_all_variants(
    raw_path: Path,
    *,
    descs: Sequence[str],
    conditions: Sequence[str],
    grid: str,
    window_offset_s: float,
    segment_duration: float,
    apply_highpass: bool,
    quantize_float16: bool,
) -> dict[tuple[str, str], dict[str, Any] | None]:
    """Preprocess a recording once and return per-(desc, condition) slices."""
    raw = mne.io.read_raw_fif(raw_path, preload=True, verbose="ERROR")
    bad_channels = ",".join(raw.info.get("bads", []))
    preproc = preprocess_raw_for_universal_brain(
        raw,
        apply_highpass=apply_highpass,
        quantize_float16=quantize_float16,
    )
    results: dict[tuple[str, str], dict[str, Any] | None] = {}
    for desc in descs:
        payload = epoch_preprocessed_raw_for_universal_brain(
            preproc,
            raw_path,
            bad_channels=bad_channels,
            desc=desc,
            conditions=conditions,
            grid=grid,
            window_offset_s=window_offset_s,
            segment_duration=segment_duration,
        )
        if payload is None:
            for cond in conditions:
                results[(desc, cond)] = None
            continue
        cond_arr = payload["condition"]
        for cond in conditions:
            mask = cond_arr == cond
            if not mask.any():
                results[(desc, cond)] = None
                continue
            results[(desc, cond)] = {
                "X": np.ascontiguousarray(payload["X"][mask], dtype=np.float32),
                "ch_names": payload["ch_names"],
                "sfreq": payload["sfreq"],
                **{
                    k: payload[k][mask]
                    for k in (
                        "obs",
                        "epoch",
                        "recording_id",
                        "source",
                        "bad_channels",
                        "subject",
                        "session",
                        "task",
                        "run",
                        "condition",
                    )
                },
            }
    return results


def run(
    bids_root: Path,
    output_dir: Path,
    *,
    descs: Sequence[str] = ("base", "baserejected"),
    conditions: Sequence[str] = ("EO_baseline", "EC_baseline"),
    task: str = "clinical",
    subjects: Sequence[str] | None = None,
    grid: str = "match_10s",
    window_offset_s: float = 1.0,
    segment_duration: float = UNIVERSAL_BRAIN_SEGMENT_DURATION,
    apply_highpass: bool = True,
    quantize_float16: bool = False,
    n_jobs: int = 1,
) -> list[Path]:
    """Preprocess all continuous recordings and save consolidated UBM 8 s files."""
    preproc_root = get_derivative_root(Path(bids_root), DerivativeStage.PREPROC)
    files = sorted(preproc_root.rglob("*desc-base_eeg.fif"))
    if subjects:
        wanted = {bids_subject(s) for s in subjects}
        files = [f for f in files if get_entities_from_fname(f)["subject"] in wanted]
    if not files:
        raise FileNotFoundError(f"No desc-base_eeg.fif files found under {preproc_root}.")

    LOGGER.info(
        "Preparing UBM 8 s epochs (%s) from %d continuous recordings on %d worker(s).",
        grid,
        len(files),
        n_jobs,
    )
    per_recording = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_process_one_for_all_variants)(
            raw_path,
            descs=descs,
            conditions=conditions,
            grid=grid,
            window_offset_s=window_offset_s,
            segment_duration=segment_duration,
            apply_highpass=apply_highpass,
            quantize_float16=quantize_float16,
        )
        for raw_path in files
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    summary: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "preproc_root": str(preproc_root),
        "n_recordings_scanned": len(files),
        "grid": grid,
        "window_offset_s": float(window_offset_s),
        "segment_duration_s": float(segment_duration),
        "target_sfreq_hz": float(UNIVERSAL_BRAIN_SFREQ),
        "passband_hz": list(UNIVERSAL_BRAIN_PASSBAND),
        "apply_highpass": bool(apply_highpass),
        "notch_hz": list(UNIVERSAL_BRAIN_NOTCH_FREQS),
        "clamp": float(UNIVERSAL_BRAIN_CLAMP),
        "quantize_float16": bool(quantize_float16),
        **ubm_upstream_provenance(),
        "outputs": {},
    }

    for desc in descs:
        for cond in conditions:
            payloads = [item[(desc, cond)] for item in per_recording if item[(desc, cond)]]
            container = stack_recording_payloads(
                payloads,
                preproc_root=preproc_root,
                grid=grid,
                window_offset_s=window_offset_s,
                apply_highpass=apply_highpass,
                quantize_float16=quantize_float16,
            )
            out_path = ubm_consolidated_epochs_path(output_dir, desc, cond, task=task)
            tmp_path = out_path.with_name(f".{out_path.name}.tmp")
            container.save(tmp_path)
            os.replace(tmp_path, out_path)
            written.append(out_path)
            n_subjects = len(set(np.asarray(container.coords["subject"]).astype(str)))
            n_recordings = len(set(np.asarray(container.coords["recording_id"]).astype(str)))
            summary["outputs"][out_path.name] = {
                "desc": desc,
                "condition": cond,
                "n_epochs": int(container.X.shape[0]),
                "n_channels": int(container.X.shape[1]),
                "n_times": int(container.X.shape[2]),
                "n_subjects": n_subjects,
                "n_recordings": n_recordings,
                "size_bytes": int(out_path.stat().st_size),
            }
            LOGGER.info(
                "Wrote %s: %d epochs, %d recordings, %d subjects (%.2f GB)",
                out_path.name,
                container.X.shape[0],
                n_recordings,
                n_subjects,
                out_path.stat().st_size / 1e9,
            )
            del container

    (output_dir / "ubm_epochs_provenance.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bids_root", required=True, help="Raw BIDS dataset root.")
    parser.add_argument("--output_dir", required=True, help="Output directory for UBM 8 s files.")
    parser.add_argument(
        "--descs",
        nargs="+",
        default=["base", "baserejected"],
        choices=["base", "baserejected"],
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["EO_baseline", "EC_baseline"],
    )
    parser.add_argument("--task", default="clinical")
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument(
        "--grid",
        default="match_10s",
        choices=["match_10s", "stride_8s"],
        help="Window grid: central 8 s of every 10 s epoch (match_10s) or 8 s stride.",
    )
    parser.add_argument("--window_offset_s", type=float, default=1.0)
    parser.add_argument("--segment_duration", type=float, default=UNIVERSAL_BRAIN_SEGMENT_DURATION)
    parser.add_argument(
        "--apply_highpass",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply 0.1 Hz high-pass along with 75 Hz low-pass (matching EegExtractor).",
    )
    parser.add_argument("--quantize_float16", action="store_true")
    parser.add_argument("--n_jobs", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(
        Path(args.bids_root),
        Path(args.output_dir),
        descs=args.descs,
        conditions=args.conditions,
        task=args.task,
        subjects=args.subjects,
        grid=args.grid,
        window_offset_s=args.window_offset_s,
        segment_duration=args.segment_duration,
        apply_highpass=args.apply_highpass,
        quantize_float16=args.quantize_float16,
        n_jobs=args.n_jobs,
    )


if __name__ == "__main__":
    main()
