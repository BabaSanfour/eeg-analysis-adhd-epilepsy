"""Zero-identifier privacy guard shared by analysis and reporting."""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["IDENTIFIER_COLUMNS", "assert_no_identifiers"]

IDENTIFIER_COLUMNS = frozenset(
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


def assert_no_identifiers(keys: Sequence[str], context: str) -> None:
    """Raise ``ValueError`` if ``keys`` contains any child or patient identifier column."""
    if found := sorted({str(k).lower() for k in keys} & IDENTIFIER_COLUMNS):
        raise ValueError(f"Identifier columns {found} are not permitted in {context}.")
