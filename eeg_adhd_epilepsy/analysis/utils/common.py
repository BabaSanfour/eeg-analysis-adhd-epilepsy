"""Cross-pipeline shared helpers for the analysis entry points.

Functions used by two or more of: classical decoding, foundation decoding,
dimensionality reduction.  Nothing in this module is pipeline-specific.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from coco_pipe.io import DataContainer, concat_streaming
from coco_pipe.io.quality import group_labels

# ---------------------------------------------------------------------------
# Config guard
# ---------------------------------------------------------------------------


def require_config(
    config: dict[str, Any],
    key: str,
    expected_type: type = list,
    cast_str: bool = False,
) -> Any:
    """Require an explicitly configured, non-empty item of the expected type.

    Raises :class:`ValueError` if the key is absent, falsy, or the wrong type.
    """
    items = config.get(key)
    if not items or not isinstance(items, expected_type):
        raise ValueError(
            f"{key} must be explicitly configured as a non-empty {expected_type.__name__}."
        )
    if expected_type is list and cast_str:
        return [str(x) for x in items]
    return items


# ---------------------------------------------------------------------------
# Family QC helpers
# ---------------------------------------------------------------------------


def families_for_analysis_unit(
    source: DataContainer,
    unit: dict,
    descriptor_families: Sequence[str] | None = None,
) -> list[str]:
    """QC grouping labels covered by one analysis unit (see coco_pipe.group_labels)."""
    group_by = (source.meta or {}).get("family_qc_group_by", "family")
    labels = group_labels(unit["container"], group_by)
    if descriptor_families and group_by == "family":
        wanted = {str(v) for v in descriptor_families}
        labels = [lbl for lbl in labels if lbl in wanted]
    return labels or ([str(unit["family"])] if unit.get("family") else [])


def qc_keys(container: DataContainer) -> np.ndarray:
    """What a family-QC flag names: an observation in one condition.

    EO and EC rows of a recording share an observation ID, so the condition is
    part of the key: a flag in one condition leaves the other in a pooled run.
    """
    ids = np.asarray(container.ids, dtype=object).astype(str)
    if "condition" not in container.coords:
        return ids
    return np.char.add(np.asarray(container.coords["condition"]).astype(str), "|" + ids)


def apply_family_qc_mask(
    container: DataContainer,
    families: Sequence[str],
    qc_config: Mapping[str, Any] | None = None,
) -> tuple[DataContainer, np.ndarray]:
    """Filter observations using only the requested families' QC decisions.

    An observation is dropped when it is flagged in more than
    ``qc.outlier.unit_outlier_group_fraction`` (default 0.2) of the requested
    families. A unit spanning a single family drops every flagged observation;
    a wide unit (flat, sensor) is not emptied by the union of many single-family
    flags. A fraction of 0.0 drops an observation flagged in any family.
    """
    bad_ids_by_family = dict(container.meta.get("family_qc_bad_ids", {}))
    if not bad_ids_by_family:
        indices = np.arange(container.X.shape[0], dtype=int)
        return container, indices
    if container.ids is None:
        raise ValueError("Family-scoped QC requires observation IDs.")
    outlier_config = (qc_config or {}).get("outlier") or {}
    max_fraction = float(outlier_config.get("unit_outlier_group_fraction", 0.2))
    ids = qc_keys(container)
    flagged = np.zeros(len(ids), dtype=int)
    for family in families:
        flagged += np.isin(ids, [str(value) for value in bad_ids_by_family.get(str(family), [])])
    keep_indices = np.flatnonzero(flagged / max(len(families), 1) <= max_fraction)
    return container.isel(obs=keep_indices), keep_indices


def apply_unit_qc(
    source: DataContainer,
    container: DataContainer,
    config: Mapping[str, Any],
    family: str | None = None,
) -> tuple[DataContainer, np.ndarray]:
    """The descriptor QC of one analysis unit (``container``, cut from ``source``): drop
    the observations flagged in more than ``qc.outlier.unit_outlier_group_fraction`` of the
    QC groups the unit spans (``family`` when it spans none). Also returns the kept rows."""
    families = families_for_analysis_unit(
        source, {"container": container, "family": family}, config.get("descriptor_families")
    )
    return apply_family_qc_mask(container, families, config.get("qc"))


# ---------------------------------------------------------------------------
# Container pooling
# ---------------------------------------------------------------------------


def _pooled_meta(metas: list[dict[str, Any]]) -> dict[str, Any]:
    """Sampling rate and units shared by the inputs, plus their merged family-QC bad ids."""
    group_by_values = {
        str(meta["family_qc_group_by"])
        for meta in metas
        if meta.get("family_qc_group_by") is not None
    }
    if len(group_by_values) > 1:
        raise ValueError(
            "Cannot pool containers with different family-QC grouping levels: "
            f"{sorted(group_by_values)}"
        )
    all_groups = {group for meta in metas for group in meta.get("family_qc_bad_ids", {})}
    merged: dict[str, Any] = {
        "family_qc_bad_ids": {
            group: sorted(
                {
                    str(obs_id)
                    for meta in metas
                    for obs_id in meta.get("family_qc_bad_ids", {}).get(group, [])
                }
            )
            for group in all_groups
        }
    }
    if group_by_values:
        merged["family_qc_group_by"] = next(iter(group_by_values))
    # units is a dict per channel type (coco-pipe's loader), so compare values, not hashes
    for key in ("sfreq", "units", "ubm_preprocessed"):
        values = [meta.get(key) for meta in metas]
        if values[0] is not None and all(value == values[0] for value in values):
            merged[key] = values[0]
    return merged


def pool_containers(containers: list[DataContainer]) -> DataContainer:
    """Concatenate conditions while preserving deferred family-QC semantics."""
    if not containers:
        raise ValueError("No containers to pool.")
    pooled = DataContainer.concat(containers, join="inner")
    pooled.meta = {**dict(pooled.meta), **_pooled_meta([c.meta for c in containers])}
    return pooled


def pool_containers_streaming(
    outlines: list[DataContainer],
    loaders: list[Callable[[], DataContainer]],
) -> DataContainer:
    """Memory-frugal :func:`pool_containers` via :func:`coco_pipe.io.concat_streaming`."""
    pooled = concat_streaming(outlines, loaders, join="inner")
    pooled.meta = {**dict(pooled.meta), **_pooled_meta([outline.meta for outline in outlines])}
    return pooled


__all__ = [
    "apply_family_qc_mask",
    "apply_unit_qc",
    "qc_keys",
    "families_for_analysis_unit",
    "pool_containers",
    "pool_containers_streaming",
    "require_config",
]
