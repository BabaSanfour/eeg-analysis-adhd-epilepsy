"""Shared persistence helpers for project-level derivative artifacts."""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

# Hash and fit/run identifier columns that pandas must read as text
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
        "run_key",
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


def write_table(df: pd.DataFrame, path: str | Path) -> Path:
    """Atomically write ``df`` to ``.parquet``, ``.csv``, or ``.tsv`` via sibling temp file."""
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = destination.suffix.lower()
    if suffix not in {".parquet", ".csv", ".tsv"}:
        raise ValueError(f"Unsupported table suffix {suffix!r} for {destination}.")
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        if suffix == ".parquet":
            with os.fdopen(fd, "wb") as handle:
                df.to_parquet(handle, index=False)
        else:
            sep = "\t" if suffix == ".tsv" else ","
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                df.to_csv(handle, sep=sep, index=False)
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return destination


def require_columns(df: pd.DataFrame, columns: Sequence[str], source: str) -> None:
    """Raise ``ValueError`` if ``df`` is missing any required columns in ``columns``."""
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s) {missing} in {source}.")


def require_key(mapping: Mapping[str, Any], key: str, source: str) -> Any:
    """Return ``mapping[key]`` or raise ``KeyError`` naming ``source`` and ``key``."""
    if key not in mapping:
        raise KeyError(f"Missing required key {key!r} in {source}.")
    return mapping[key]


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
