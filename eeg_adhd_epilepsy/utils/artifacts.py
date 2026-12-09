"""Shared persistence helpers for project-level derivative artifacts."""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Any

import yaml

# Hash, fingerprint, and identifier columns that pandas must read as text
# (a hex hash like "1e6901662335" otherwise overflows pandas' C float parser).
CSV_TEXT_DTYPES: dict[str, type] = dict.fromkeys(
    (
        "config_hash",
        "run_hash",
        "selection_fingerprint",
        "checkpoint_revision",
        "fit",
        "fit_id",
        "unit",
        "unit_id",
        "unit_key",
        "unit_name",
        "run_variant",
        "run_prefix",
        "run_key",
        "subject_session_prefix",
        "subject_session_key",
        "filepath",
        "id",
        "subject",
        "subject_id",
        "participant_id",
        "patient_id",
        "patient_group_id",
        "study_id",
        "child",
        "child_id",
        "group_id",
        "recording_id",
        "sample_id",
        "obs_id",
        "session",
        "session_id",
        "run",
        "run_id",
    ),
    str,
)


def write_text_atomic(path: str | Path, text: str) -> None:
    """Atomically replace a text file using a process-unique sibling temporary."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # os.open applies the umask as for any new file; tempfile.mkstemp would make it
    # owner-only (0600), and the rename keeps that mode.
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def freeze_config_used(
    config: Mapping[str, Any],
    derivative_root: str | Path,
    *,
    volatile_keys: Collection[str] = (),
    sanitize: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
    overwrite: bool = False,
    mismatch_message: str = "Existing derivative root uses a different configuration.",
) -> Path:
    """Write or verify the canonical ``config_used.yaml`` snapshot for a root."""
    snapshot = {key: value for key, value in config.items() if key not in volatile_keys}
    serialized = yaml.safe_dump(
        dict(sanitize(snapshot)) if sanitize is not None else snapshot,
        sort_keys=True,
    )
    path = Path(derivative_root) / "config_used.yaml"
    if path.exists():
        if path.read_text(encoding="utf-8") == serialized:
            return path
        if not overwrite:
            raise ValueError(mismatch_message)
    write_text_atomic(path, serialized)
    return path
