"""Canonical report directory layout."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from mne_bids import get_entities_from_fname

from eeg_adhd_epilepsy.io.bids import bids_session_label, bids_subject_label
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config


class ReportStage(StrEnum):
    """Allowed report namespaces."""

    EEG_PRE_BASE = "eeg_pre_base"
    RAW_QC_PRE_BASE = "raw_qc_pre_base"
    BASE_QC = "base_qc"
    CORRECT_QC = "correct_qc"
    DENOISE_QC = "denoise_qc"
    COMPARE = "compare"
    DESCRIPTOR_QC = "descriptor_qc"
    DIM_REDUCTION = "dim_reduction"
    DECODING = "decoding"


def default_reports_root(bids_root: Path) -> Path:
    """Return the default reports directory beside a BIDS dataset."""
    return Path(bids_root).expanduser().parent / "reports"


def resolve_report_path(base: Path, raw: str | Path, *, derived_dir: Path | None = None) -> Path:
    """Resolve a report config path relative to ``base`` or ``derived_dir``."""
    text = str(raw)
    if derived_dir is not None and text.startswith("derived/"):
        return (derived_dir / text.removeprefix("derived/")).expanduser().resolve()
    path = Path(text).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def parse_report_cli(
    argv: Sequence[str] | None, description: str
) -> tuple[dict[str, Any], Path, dict[str, Any], Path, bool]:
    """Parse standard ``--config/--output-dir/--derived-dir/--path`` report CLI arguments."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", type=Path, required=True)
    for f in ("--output-dir", "--derived-dir"):
        p.add_argument(f, type=Path, default=None)
    p.add_argument("--path", action="append", default=[], metavar="KEY=PATH")
    a = p.parse_args(argv)
    cfg_file = Path(a.config).expanduser().resolve()
    raw, base = load_yaml_config(cfg_file), cfg_file.parent
    ddir = Path(a.derived_dir).expanduser().resolve() if a.derived_dir else None
    raw_p = dict(raw["paths"])
    for k, v in (s.split("=", 1) for s in a.path):
        raw_p[k] = None if not v else ([v] if isinstance(raw["paths"].get(k), list) else v)
    res = lambda x: resolve_report_path(base, x, derived_dir=ddir)  # noqa: E731
    paths = {
        k: ([res(x) for x in v] if isinstance(v, list) else res(v))
        for k, v in raw_p.items()
        if v is not None
    }
    out_dir = (
        Path(a.output_dir).expanduser().resolve()
        if a.output_dir
        else resolve_report_path(base, raw["outputs"]["output_dir"])
    )
    return raw, cfg_file, paths, out_dir, a.output_dir is not None


def subject_report_dir(
    reports_root: Path,
    subject: str,
    session: str,
    stage: ReportStage,
    *,
    create: bool = False,
) -> Path:
    """Return ``reports/subjects/sub-<subject>/ses-<session>/<stage>``."""
    if not isinstance(stage, ReportStage):
        raise TypeError(f"stage must be a ReportStage, got {stage!r}")
    path = (
        Path(reports_root).expanduser()
        / "subjects"
        / bids_subject_label(subject)
        / bids_session_label(session)
        / stage.value
    )
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def summary_report_dir(
    reports_root: Path,
    stage: ReportStage,
    *,
    create: bool = False,
) -> Path:
    """Return ``reports/summary/<stage>``."""
    if not isinstance(stage, ReportStage):
        raise TypeError(f"stage must be a ReportStage, got {stage!r}")
    path = Path(reports_root).expanduser() / "summary" / stage.value
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def descriptor_qc_report_name(subject: str, session: str) -> str:
    """Filename of a subject's descriptor-QC HTML report (one per session, all conditions)."""
    return f"{bids_subject_label(subject)}_{bids_session_label(session)}_descriptor_qc_report.html"


def build_bids_report_ids(
    filepath: Path,
) -> dict[str, str | tuple[str | None, str | None] | tuple[str | None, str | None, str | None]]:
    """Build shared run-aware identifiers for reports and aggregation."""
    comps = get_entities_from_fname(filepath)
    subject = comps["subject"] or "unknown"
    session = comps["session"]
    run = comps["run"]
    subject_id = bids_subject_label(subject)
    subject_session_prefix = (
        subject_id if not session else f"{subject_id}_{bids_session_label(session)}"
    )
    run_prefix = subject_session_prefix if not run else f"{subject_session_prefix}_run-{run}"
    return {
        "subject": subject,
        "session": session or "",
        "subject_id": subject_id,
        "session_id": session or "",
        "run_id": run or "",
        "subject_session_prefix": subject_session_prefix,
        "run_prefix": run_prefix,
        "subject_session_key": (subject_id, session or ""),
        "run_key": (subject_id, session or "", run or ""),
    }
