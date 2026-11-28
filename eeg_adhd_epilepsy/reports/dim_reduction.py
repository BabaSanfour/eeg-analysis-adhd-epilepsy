"""Dimensionality-reduction 2D/3D report assembly (study wiring).

The generic section builders live in :mod:`coco_pipe.report.dim_reduction_sweep`.
This module supplies the EEG-specific policy — dataset loading, metadata-column
exclusions, the topomap channel vocabulary and the cohort summary — and wires
them into :func:`~coco_pipe.report.build_dataset_report`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.report import DimReductionReportContext, Report, build_dataset_report

from eeg_adhd_epilepsy.analysis.dataset import build_dataset
from eeg_adhd_epilepsy.metadata.schema import EPILEPSY_MED_COLS
from eeg_adhd_epilepsy.reports._common import (
    MODE_TITLES,
    add_overview_cohort_summary,
    family_label,
)
from eeg_adhd_epilepsy.utils.constants import BASIC_1020_CHANNELS

_UNIT_LABELS = {
    "flat": "global",
    "sensor": "sensor",
    "family": "family",
    "subfamily": "subfamily",
    "sensor_within_family": "sensor",
    "sensor_within_subfamily": "sensor",
    "feature": "feature",
    "feature_within_family": "feature",
    "descriptor": "descriptor",
    "descriptor_sensor": "descriptor × sensor",
}

_PLOT_META_EXCLUDED_COLUMNS = {
    "obs",
    "channel",
    "time",
    "subject",
    "participant_id",
    "patient_id",
    "patient_group_id",
    "obs_id",
    "run",
    "recording_id",
    "eeg_date",
    *EPILEPSY_MED_COLS,
}
_PLOT_META_EXCLUDED_NORMALIZED = {
    "obs",
    "subject",
    "channel",
    "time",
    "studyid",
    "patientid",
    "patientgroupid",
    "obsid",
    "run",
    "recordingid",
    "eegdate",
    "age",
    "epochcount",
    "firsteeg",
    "psychostimulant",
}
_FIT_FAILURE_COLUMNS = [
    "scope",
    "condition",
    "analysis_mode",
    "family",
    "unit_name",
    "reducer",
    "n_components",
    "status",
    "error",
    "timestamp",
]


def _eye_state_extractor(meta: dict[str, np.ndarray]) -> np.ndarray | None:
    """Derive an EO/EC eye-state series from the ``condition`` metadata column."""
    if "condition" not in meta:
        return None

    def _get_eye_state(val: Any) -> str:
        v = str(val).lower()
        if v.startswith("eo"):
            return "EO"
        if v.startswith("ec"):
            return "EC"
        return str(val)

    eye_state = np.array([_get_eye_state(v) for v in meta["condition"]], dtype=object)
    return eye_state if len(np.unique(eye_state)) > 1 else None


def generate_dataset_report(
    args,
    output_root: Path,
    fit_runs_path: Path,
    reducers: Sequence[str],
    meta_df: pd.DataFrame,
    containers_by_scope: dict[tuple[str, str], Any] | None,
    dataset_stats: list[dict[str, Any]] | None,
    eval_specs: Sequence[dict[str, Any]],
    pooled_condition: str,
) -> Report:
    """Build the 2D/3D dimensionality-reduction visualization report for one mode."""
    fam_label = family_label(args)
    run_label = args.run_label or args.dataset_name
    report_title = (
        f"Dimensionality Reduction: {run_label} "
        f"[{MODE_TITLES.get(args.analysis_mode, args.analysis_mode)} / "
        f"{args.representation} / {args.input_mode}]"
    )
    if fam_label:
        report_title += f" [{fam_label}]"

    excluded_columns = set(_PLOT_META_EXCLUDED_COLUMNS)
    excluded_normalized = set(_PLOT_META_EXCLUDED_NORMALIZED)
    if getattr(args, "color_by", None) == "subject":
        excluded_columns.difference_update({"subject", args.subject_col})
        excluded_normalized.difference_update(
            {"subject", "".join(ch for ch in args.subject_col.lower() if ch.isalnum())}
        )

    ctx = DimReductionReportContext(
        analysis_mode=args.analysis_mode,
        selection_metric="",
        selection_eval_name="",
        reducers=list(reducers),
        conditions=list(args.conditions),
        container_builder=lambda condition: build_dataset(
            args, meta_df, condition, target_col=None
        ),
        output_root=output_root,
        eval_specs=eval_specs,
        interactive=args.interactive,
        input_mode=args.input_mode,
        representation=args.representation,
        family_label=fam_label,
        run_pooled=args.run_pooled,
        pooled_condition=pooled_condition,
        dataset_name=args.dataset_name,
        report_title=report_title,
        excluded_columns=frozenset(excluded_columns),
        excluded_normalized=frozenset(excluded_normalized),
        excluded_normalized_substrings=("psychostimulant",),
        excluded_suffixes=("_bool", "_clean"),
        meta_extractors={"eye_state": _eye_state_extractor},
        topomap_channels=frozenset(BASIC_1020_CHANNELS),
        unit_labels=_UNIT_LABELS,
        fit_failure_columns=_FIT_FAILURE_COLUMNS,
        eval_failure_columns=[],
    )

    return build_dataset_report(
        ctx,
        fit_runs_path=fit_runs_path,
        eval_runs_path=output_root / "runs" / "eval_runs.json",
        containers_by_scope=containers_by_scope,
        dataset_stats=dataset_stats,
        overview_extras=lambda overview_sec: add_overview_cohort_summary(
            overview_sec,
            args,
            eval_specs,
            containers_by_scope,
            pooled_condition,
        ),
    )
