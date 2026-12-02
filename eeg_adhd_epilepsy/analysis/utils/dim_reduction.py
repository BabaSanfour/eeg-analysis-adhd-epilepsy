"""Study-level dimensionality-reduction orchestration helpers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from coco_pipe.dim_reduction import supports_nested_components
from coco_pipe.io import (
    DESCRIPTOR_ONLY_ANALYSIS_MODES,
    DataContainer,
    SklearnWrapper,
)
from coco_pipe.utils import slug
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler

from eeg_adhd_epilepsy.analysis.utils.hashing import normalize_scientific_paths


def validate_inputs(args: Any) -> None:
    """Validate dimensionality reduction specific configuration dependencies."""
    if len(args.filter_col) != len(args.filter_val):
        raise ValueError("--filter_col and --filter_val must be provided in matching pairs.")
    if args.input_mode == "descriptors":
        if not args.descriptor_table_path:
            raise ValueError("--descriptor_table_path is required when --input_mode descriptors.")
        if args.descriptor_max_abs_value is not None and args.descriptor_max_abs_value <= 0:
            raise ValueError("--descriptor_max_abs_value must be positive when provided.")
    if args.input_mode == "foundation_embeddings":
        if not args.embedding_derivative_root:
            raise ValueError("--embedding_derivative_root is required for foundation embeddings.")
        if not args.embedding_model_key:
            raise ValueError("--embedding_model_key is required to keep model spaces separate.")

    if args.run_label is None:
        args.run_label = args.dataset_name
    if args.run_label is None:
        raise ValueError(
            "Provide run_label (or dataset_name) in the config to name the output cohort folder."
        )

    if args.descriptor_families and args.input_mode != "descriptors":
        raise ValueError("--descriptor_families is only supported for descriptor inputs.")
    if args.descriptor_families:
        invalid_families = [
            family
            for family in args.descriptor_families
            if family not in ("band", "complexity", "param")
        ]
        if invalid_families:
            raise ValueError(
                f"Unknown descriptor families: {invalid_families}. "
                f"Valid families: {['band', 'complexity', 'param']}"
            )


def build_and_validate_mode_specs(
    args: Any,
) -> tuple[dict[str, dict[str, Any]], list[tuple[str, str]]]:
    """Per-analysis-mode specs (reducers + n_components), in plan order."""
    analysis_modes = getattr(args, "analysis_modes", None)
    if not isinstance(analysis_modes, Mapping):
        raise ValueError(
            "The analysis config must declare `analysis_modes` (a mode -> spec mapping)."
        )
    specs = {
        str(mode): {str(reducer): [int(n) for n in dims] for reducer, dims in (spec or {}).items()}
        for mode, spec in analysis_modes.items()
    }
    empty = [mode for mode, spec in specs.items() if not spec or not all(spec.values())]
    if empty:
        raise ValueError(
            f"Every analysis mode must map reducers to n_components; empty for: {sorted(empty)}."
        )
    tasks = [(mode, str(args.representation or "")) for mode in specs]

    input_mode = getattr(args, "input_mode", None)
    for mode, representation in tasks:
        if mode in DESCRIPTOR_ONLY_ANALYSIS_MODES and input_mode != "descriptors":
            raise ValueError(f"analysis_mode='{mode}' is only supported for descriptor inputs.")
        if input_mode == "foundation_embeddings" and mode != "flat":
            raise ValueError("Foundation embeddings currently support analysis_mode='flat' only.")
        if input_mode == "raw":
            if mode not in {"flat", "sensor"}:
                raise ValueError("Raw inputs support only analysis_mode 'flat' or 'sensor'.")
        if input_mode in ("raw", "foundation_embeddings"):
            if representation not in ("epoch", "recording"):
                raise ValueError(
                    f"representation must be 'epoch' or 'recording', got '{representation}'."
                )

    return specs, tasks


def build_output_root(bids_root: Path, args: Any, mode: str, representation: str) -> Path:
    """Build the final output root directory for a given dim reduction run."""
    from eeg_adhd_epilepsy.io.bids import ResultStage, get_results_root

    output_base = (
        Path(args.derivative_root).expanduser()
        if getattr(args, "derivative_root", None)
        else get_results_root(bids_root, ResultStage.DIM_REDUCTION)
    )

    input_token = (
        f"foundation_{args.embedding_model_key}"
        if args.input_mode == "foundation_embeddings"
        else args.input_mode
    )

    parts = [input_token, mode, representation, f"cfg-{args.run_config_hash}"]
    run_variant = "_".join(slug(str(part)) for part in parts if part)
    args.run_variant = run_variant

    output_dataset_name = slug(args.run_label)
    return output_base / output_dataset_name / run_variant


def build_input_signature(
    args: Any,
    unit_spec: dict[str, Any],
) -> dict[str, Any]:
    """Build the provenance signature for a specific analysis unit."""
    bids_root = getattr(args, "bids_root", None)
    portable_bids_root = str(Path(bids_root).expanduser()) if bids_root else None
    filter_specs = [
        {"column": str(col), "values": [str(value) for value in vals]}
        for col, vals in zip(args.filter_col, args.filter_val)
        if vals
    ]

    input_signature: dict[str, Any] = {
        "input_mode": args.input_mode,
        "analysis_mode": args.analysis_mode,
        "run_config_hash": args.run_config_hash,
        "filters": filter_specs,
        "group_filters": args.group_filters,
        "unit_type": unit_spec["unit_type"],
        "unit_name": unit_spec["unit_name"],
        "run_label": args.run_label,
        "qc": args.qc,
        "scaling": getattr(args, "scaling", None),
    }

    if args.input_mode == "raw":
        input_signature.update(
            {
                "representation": args.representation,
                "bids_root": portable_bids_root,
                "use_derivatives": bool(args.use_derivatives),
                "task": args.task,
                "segment_duration": float(args.segment_duration),
                "overlap": float(args.overlap),
                "desc": args.desc,
            }
        )
    elif args.input_mode == "descriptors":
        input_signature.update(
            {
                "bids_root": portable_bids_root,
                "representation": args.representation or "",
                "descriptor_table_path": str(Path(args.descriptor_table_path).expanduser()),
                "descriptor_families": list(args.descriptor_families or []),
                "descriptor_max_abs_value": args.descriptor_max_abs_value,
                "location_statistic": args.location_statistic,
                "family": unit_spec.get("family"),
            }
        )
    elif args.input_mode == "foundation_embeddings":
        input_signature.update(
            {
                "bids_root": portable_bids_root,
                "embedding_derivative_root": str(Path(args.embedding_derivative_root).expanduser()),
                "representation": args.representation or "",
                "embedding_aggregate_by": getattr(args, "embedding_aggregate_by", None),
                "embedding_model_key": args.embedding_model_key,
            }
        )
    else:
        raise ValueError(f"Unsupported input_mode '{args.input_mode}'.")

    return normalize_scientific_paths(input_signature)


def build_run_config_payload(
    args: Any,
    reducers: list[str],
) -> dict[str, Any]:
    """Return the scientific configuration that isolates one run namespace."""
    payload = {
        "dataset_name": args.dataset_name,
        "run_label": args.run_label,
        "input_mode": args.input_mode,
        "analysis_mode": args.analysis_mode,
        "conditions": list(args.conditions),
        "run_pooled": bool(args.run_pooled),
        "reducers": list(reducers),
        "subject_col": args.subject_col,
        "subjects": list(args.subjects or []),
        "filter_col": list(args.filter_col),
        "filter_val": list(args.filter_val),
        "group_filters": args.group_filters,
        "match_covariates": getattr(args, "match_covariates", None),
        "max_windows_per_child": getattr(args, "max_windows_per_child", None),
        "reducer_params": getattr(args, "reducer_params", None),
        "qc": args.qc,
        "scaling": getattr(args, "scaling", None),
        "bids_root": args.bids_root,
        "use_derivatives": bool(args.use_derivatives),
        "task": args.task,
    }

    if args.input_mode == "raw":
        payload.update(
            {
                "representation": args.representation,
                "segment_duration": args.segment_duration,
                "overlap": args.overlap,
                "desc": args.desc,
            }
        )

    if args.input_mode == "foundation_embeddings":
        payload.update(
            {
                "embedding_derivative_root": args.embedding_derivative_root,
                "representation": args.representation or "",
                "embedding_aggregate_by": getattr(args, "embedding_aggregate_by", None),
                "embedding_model_key": args.embedding_model_key,
            }
        )

    if args.input_mode == "descriptors" or args.descriptor_families:
        payload.update(
            {
                "representation": args.representation or "",
                "descriptor_families": list(args.descriptor_families or []),
                "descriptor_table_path": args.descriptor_table_path,
                "descriptor_max_abs_value": args.descriptor_max_abs_value,
                "location_statistic": args.location_statistic,
            }
        )

    return normalize_scientific_paths(payload)


def group_fit_requests(
    requests: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Group fit requests into the units of parallel work.

    A *nested* reducer (PCA/SVD) is fitted once at the largest ``n_components``
    and sliced, so its sweep stays in one group. A *non-nested* reducer (UMAP)
    splits into one singleton group per ``n_components`` so workers run in parallel.
    """
    groups: OrderedDict[tuple[Any, ...], list[dict[str, Any]]] = OrderedDict()
    for request in requests:
        fit_payload = request["fit_payload"]
        reducer = fit_payload["reducer"]
        key: tuple[Any, ...] = (
            fit_payload["scope"],
            fit_payload["condition"],
            fit_payload["unit_key"],
            reducer,
        )
        if not supports_nested_components(reducer):
            key = (*key, fit_payload["n_components"])
        groups.setdefault(key, []).append(request)
    return list(groups.values())


def scale_features(container: DataContainer, scaling: Mapping[str, Any] | None):
    """Scale each feature of an (obs, feature) container as ``scaling`` asks."""
    if not scaling:
        return container
    scalers = {"robust": RobustScaler, "standard": StandardScaler}
    if scaling.get("method") not in scalers:
        raise ValueError(f"scaling.method must be one of {sorted(scalers)}.")
    steps = [scalers[scaling["method"]]()]
    if scaling.get("clip") is not None:
        clip = float(scaling["clip"])
        steps.append(FunctionTransformer(np.clip, kw_args={"a_min": -clip, "a_max": clip}))
    return SklearnWrapper(make_pipeline(*steps)).fit_transform(container)


def leading_components(container: DataContainer, n_components: int) -> DataContainer:
    """The container's ``n_components`` leading principal components (seeded PCA)."""
    n_components = min(int(n_components), *np.asarray(container.X).shape)
    return SklearnWrapper(PCA(n_components=n_components, random_state=42)).fit_transform(container)


__all__ = [
    "build_and_validate_mode_specs",
    "build_input_signature",
    "build_output_root",
    "build_run_config_payload",
    "group_fit_requests",
    "leading_components",
    "scale_features",
    "validate_inputs",
]
