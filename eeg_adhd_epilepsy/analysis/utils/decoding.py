"""Shared study-level decoding helpers.

Small utilities plus a thin re-export layer over coco-pipe decoding primitives,
together with the sweep-preparation and result-summarization logic shared by the
classical, foundation, child-level and medication-contrast entry points.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.decoding import (
    ClassicalModelConfig,
    CVConfig,
    ExperimentConfig,
    ReducerConfig,
    TuningConfig,
    prepare_target,
    redact_sensitive,
    safe_group_n_splits,
)
from coco_pipe.io import (
    DESCRIPTOR_ONLY_ANALYSIS_MODES,
    DataContainer,
)
from coco_pipe.utils import slug, stable_hash

from eeg_adhd_epilepsy.analysis.utils.common import require_config
from eeg_adhd_epilepsy.analysis.utils.hashing import normalize_scientific_paths

_NON_SCIENTIFIC_HASH_KEYS = frozenset(
    {
        "derivative_root",
        "reports_only",
        "compare_only",
        "reports_root",
        "n_jobs",
        "inner_n_jobs",
        "overwrite",
        "verbose",
        "report_asset_urls",
        "detailed_unit_reports",
        "detailed_unit_report_modes",
        "foundation_report_sections",
        "write_shared_comparison_report",
    }
)


def primary_success_mask(frame: pd.DataFrame) -> pd.Series:
    """Boolean mask selecting successful primary rows in a sweep result frame."""
    if not {"status", "primary"}.issubset(frame.columns):
        return pd.Series(False, index=frame.index)
    return (frame["status"] == "success") & frame["primary"].fillna(False).astype(bool)


def scientific_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Drop orchestration-only keys so run identity ignores them.

    Both the run-variant directory hash and the per-unit resume hash must be
    computed over the same key set: keys in ``_NON_SCIENTIFIC_HASH_KEYS`` (worker
    counts, verbosity, overwrite/reports toggles) change how a run executes but
    not what it computes, so including them would make a resume after e.g. an
    ``n_jobs`` change spuriously mismatch the stored manifest.
    """
    scientific = {
        key: value for key, value in dict(config).items() if key not in _NON_SCIENTIFIC_HASH_KEYS
    }
    return normalize_scientific_paths(scientific)


def resolve_decoding_paths(
    config: Mapping[str, Any], input_mode: str
) -> tuple[Path, Path, Path, pd.DataFrame | None, str, Path, str]:
    """Resolve standard paths and hashes for a decoding run.

    Calculates the stable config hash and constructs identical `run_variant` layouts
    for classical and foundation scripts.
    """
    from eeg_adhd_epilepsy.io.bids import (
        ResultStage,
        get_results_root,
        read_participants,
    )
    from eeg_adhd_epilepsy.io.report_paths import (
        ReportStage,
        default_reports_root,
        summary_report_dir,
    )

    bids_root = Path(config["bids_root"]).expanduser()
    metadata = (
        read_participants(Path(config["metadata"]).expanduser()) if config.get("metadata") else None
    )

    cfg_hash = stable_hash(redact_sensitive(scientific_config(config)), length=12)
    run_variant = f"{slug(input_mode)}_cfg-{cfg_hash}"
    dataset_name_slug = slug(config.get("run_label", config["dataset_name"]))

    decoding_root = (
        Path(config["derivative_root"]).expanduser()
        if config.get("derivative_root")
        else get_results_root(bids_root, ResultStage.DECODING)
    )
    derivative_root = decoding_root / dataset_name_slug / run_variant
    reports_root = Path(config.get("reports_root", default_reports_root(bids_root))).expanduser()
    report_root = (
        summary_report_dir(reports_root, ReportStage.DECODING) / dataset_name_slug / run_variant
    )
    return (
        bids_root,
        derivative_root,
        report_root,
        metadata,
        cfg_hash,
        reports_root,
        dataset_name_slug,
    )


def foundation_provenance(
    model_cfg: Mapping[str, Any],
    spec: Any,
    *,
    config_hash: str,
) -> dict[str, Any]:
    """Provenance row shared by the foundation extraction and decoding sweeps.

    Centralizing the model/window/spec fields keeps the embedding-extraction and
    decoding manifests byte-for-byte comparable; if they drift, joins across the
    two derivative trees stop lining up.
    """
    return {
        "config_hash": config_hash,
        "model_key": str(model_cfg["model_key"]),
        "pooling": str(model_cfg.get("pooling", "mean")),
        "segment_duration": float(model_cfg["segment_duration"]),
        "overlap": float(model_cfg["overlap"]),
        "use_derivatives": bool(model_cfg["use_derivatives"]),
        "expected_sfreq": float(spec.pretrained_sfreq),
    }


def class_order_skip_reason(
    values: Any, target_name: str, class_order: Sequence[Any] | None
) -> str | None:
    """Reason to skip a categorical target whose observed classes dropped below ``class_order``."""
    if not class_order:
        return None
    n_classes = int(pd.Series(values).dropna().nunique())
    if n_classes != len(class_order):
        return (
            f"Target '{target_name}' has {n_classes} of {len(class_order)} classes "
            f"(class_order={list(class_order)})."
        )
    return None


def two_label_children(children: Iterable[Any], labels: Iterable[Any]) -> list[str]:
    """Children whose rows carry more than one label, sorted."""
    counts = (
        pd.Series(list(labels), dtype=object)
        .groupby(pd.Series(list(children), dtype=object).astype(str))
        .nunique()
    )
    return sorted(counts.index[counts > 1])


def prepare_decoding_scope(
    container: DataContainer,
    eval_spec: Mapping[str, Any],
    scope: str,
    group_col: str,
    session_col: str,
    subject_col: str,
    requested_splits: int,
) -> tuple[DataContainer, Any, Any, pd.DataFrame, int]:
    """Prepare labels, metadata, groups, IDs, and viable grouped folds."""
    selected, y, groups, metadata = prepare_target(
        container,
        eval_spec,
        group_col=group_col,
    )
    missing = [
        column for column in (subject_col, session_col, "group_id") if column not in metadata
    ]
    if missing:
        raise ValueError(
            "Decoding metadata must explicitly provide subject, session, and "
            f"group columns. Missing: {missing}"
        )
    metadata = metadata.copy()
    normalized_columns = {str(column).casefold() for column in metadata}
    if "subject" not in normalized_columns:
        metadata["Subject"] = metadata[subject_col].astype(str)
    if "session" not in normalized_columns:
        metadata["Session"] = metadata[session_col].astype(str)
    # Natural keys (scope, condition, observation id): the same recording or epoch
    # gets the same SampleID in every unit and run, which is what lets two runs'
    # predictions be paired. A position suffix is added only if keys collide.
    keys = metadata["sample_id"].astype(str)
    if "condition" in metadata:
        keys = metadata["condition"].astype(str) + "_" + keys
    keys = f"{scope}_" + keys
    if not keys.is_unique:
        keys = keys + "_" + pd.Series(range(len(keys)), index=keys.index).astype(str)
    metadata["sample_id"] = keys.to_numpy()
    # What an epoch-level fit is also scored by (CVConfig.score_by). EO and EC
    # epochs of one file share recording_id; they are scored apart.
    if "recording_id" in metadata:
        recording = metadata["recording_id"].astype(str)
        if "condition" in metadata:
            recording = metadata["condition"].astype(str) + "_" + recording
        metadata["recording"] = recording
    # The chance test pools predictions per unit and needs one label per unit: a
    # group counts once for a between-subject target, and once per label when the
    # target varies within it (EO vs EC), where pooling a subject's two conditions
    # into one prediction is wrong for one of them by construction.
    metadata["inference_unit"] = (
        metadata["group_id"].astype(str)
        + "_"
        + pd.Series(list(y), index=metadata.index).astype(str)
    )
    n_splits = safe_group_n_splits(y, groups, requested=requested_splits)
    return selected, y, groups, metadata, n_splits


@dataclass
class ClassicalPlan:
    """Validated method plan for a classical decoding sweep.

    Holds the derived, checked configuration (input/source modes, the analysis-mode
    order, per-model configs/grids/mode filters, tuning, selection
    passes, and target specs) so the entry point stays a thin loader + runner,
    mirroring the dim-reduction ``build_and_validate_mode_specs`` split.
    """

    input_mode: str
    analysis_modes: list[str]
    model_configs: dict[str, ClassicalModelConfig]
    model_analysis_modes: dict[str, set[str] | None]
    model_grids: dict[str, dict[str, Any]]
    tuning_cfg: dict[str, Any]
    selection_specs: list[dict[str, Any]]
    evals: list[dict[str, Any]]
    transforms: list[str]
    transform_params: dict[str, dict[str, Any]]
    reducer_enabled: bool
    reducer_cfg: dict[str, Any]
    metrics: list[str]


def build_classical_plan(config: Mapping[str, Any]) -> ClassicalPlan:
    """Validate config into a :class:`ClassicalPlan` (raises on bad input)."""
    input_mode = config["input_mode"]
    if input_mode not in {"descriptors", "foundation_embeddings", "metadata"}:
        raise ValueError(
            f"Invalid input_mode '{input_mode}'. Classical decoding requires "
            "'descriptors', 'foundation_embeddings' or 'metadata'."
        )

    analysis_modes = require_config(
        dict(config),
        "analysis_modes",
        expected_type=list,
        cast_str=True,
    )

    for mode in analysis_modes:
        if mode in DESCRIPTOR_ONLY_ANALYSIS_MODES and input_mode != "descriptors":
            raise ValueError(f"analysis_mode='{mode}' is only supported for descriptor inputs.")
        if input_mode in {"foundation_embeddings", "metadata"} and mode != "flat":
            raise ValueError(
                f"analysis_mode='{mode}' is not supported for {input_mode} inputs; "
                "use analysis_mode='flat'."
            )

    evals_spec = require_config(dict(config), "evals", expected_type=list)
    model_specs = require_config(dict(config), "models", expected_type=dict)

    model_configs = {
        name: ClassicalModelConfig(
            estimator=spec["estimator"],
            params=dict(spec.get("params", {})),
        )
        for name, spec in model_specs.items()
    }
    model_analysis_modes = {
        name: (
            {str(mode) for mode in spec["analysis_modes"]} if spec.get("analysis_modes") else None
        )
        for name, spec in model_specs.items()
    }

    model_grids = {
        name: dict(spec["grid"]) for name, spec in model_specs.items() if spec.get("grid")
    }

    selection_specs = require_config(dict(config), "feature_selection", expected_type=list)
    for spec in selection_specs:
        method = str(spec.get("method", "none"))
        if method not in {"none", "sfs"}:
            raise ValueError(
                "feature_selection supports only method='none' and method='sfs'; "
                f"got method='{method}'."
            )
        if method == "sfs" and spec.get("n_features") is None and spec.get("tol") is None:
            name = spec.get("name", "sfs")
            raise ValueError(f"feature_selection entry '{name}' must set either n_features or tol.")
        if unknown := sorted(set(spec.get("models") or []) - set(model_specs)):
            raise ValueError(
                f"feature_selection entry '{spec.get('name', method)}' names unknown "
                f"models {unknown}."
            )

    metrics = require_config(dict(config), "metrics", expected_type=list)
    transforms = [str(value) for value in config.get("transforms", ["none"])]
    if input_mode != "foundation_embeddings" and transforms != ["none"]:
        raise ValueError("Subject transforms are only supported for foundation embeddings.")
    if unknown := sorted(set(transforms) - {"none", "leace"}):
        raise ValueError(
            f"Unknown transforms {unknown}: decoding takes 'none' and 'leace' (fitted in "
            "each fold)."
        )
    reducer_cfg = dict(config.get("reducer") or {})

    return ClassicalPlan(
        input_mode=input_mode,
        analysis_modes=analysis_modes,
        model_configs=model_configs,
        model_analysis_modes=model_analysis_modes,
        model_grids=model_grids,
        tuning_cfg=dict(config.get("tuning") or {}),
        selection_specs=selection_specs,
        evals=evals_spec,
        transforms=transforms,
        transform_params={
            str(name): dict(params or {})
            for name, params in (config.get("transform_params") or {}).items()
        },
        reducer_enabled=bool(reducer_cfg.get("enabled", False)),
        reducer_cfg=reducer_cfg,
        metrics=metrics,
    )


def load_condition_scope(
    config: Mapping[str, Any], condition: str, eval_spec: Mapping[str, Any]
) -> tuple[DataContainer, pd.DataFrame, np.ndarray]:
    """One condition's rows for ``eval_spec``, loaded as classical decoding loads them.

    Returns the selected container, its decoding metadata (``group_id`` is the child) and
    the binary labels (the positive class as 1).
    """
    from eeg_adhd_epilepsy.analysis.dataset import build_dataset

    input_mode = config["input_mode"]
    metadata = resolve_decoding_paths(config, input_mode=input_mode)[3]
    loader_args = build_loader_args(config, input_mode=input_mode, layout_mode="flat")
    container = build_dataset(loader_args, metadata, condition, target_col=None)
    selected, y, _, meta, _ = prepare_decoding_scope(
        container,
        eval_spec,
        scope=condition,
        group_col=eval_spec.get("group_col", config.get("group_col", "patient_group_id")),
        session_col=config.get("session_col", "session"),
        subject_col=config["subject_col"],
        requested_splits=int(config.get("cv", {}).get("n_splits", 5)),
    )
    return selected, meta, (np.asarray(y) == 1).astype(int)


def oof_predictions(result: Any) -> pd.DataFrame:
    """Out-of-fold predictions of a decoding result; a failed fit raises its error."""
    errors = [r["error"] for r in result.raw.values() if "error" in r]
    if errors:
        raise RuntimeError(f"Decoding failed: {errors[0]}")
    return result.get_predictions()


def linear_experiment_config(
    config: Mapping[str, Any],
    n_components: int | None | dict[str, int | None],
    *,
    cv: CVConfig | None = None,
    tuning_cv: CVConfig | None = None,
    return_estimator: bool = False,
) -> ExperimentConfig:
    """The config's one classical model on standardised, optionally PCA-reduced features.

    ``n_components`` is one PCA size, one per feature block, or ``None`` (no PCA). The
    model's grid is tuned by an inner CV (``tuning``, defaulting to stratified CV); the
    outer CV defaults to the predefined ``fold`` column.
    """
    (name, spec), *rest = dict(config["models"]).items()
    if rest:
        raise ValueError("A linear decoding config must define exactly one model.")
    seed = int(config["random_state"])
    tuning = dict(config.get("tuning") or {})
    grid = dict(spec.get("grid") or {})
    sizes = n_components.values() if isinstance(n_components, dict) else [n_components]
    use_pca = any(size is not None for size in sizes)
    return ExperimentConfig(
        models={
            name: ClassicalModelConfig(
                estimator=spec["estimator"],
                params={**dict(spec.get("params", {})), "random_state": seed},
            )
        },
        grids={name: grid} if grid else None,
        cv=cv or CVConfig(strategy="predefined", fold_col="fold"),
        tuning=TuningConfig(
            enabled=True,
            search_type="grid",
            scoring=tuning.get("scoring", "roc_auc"),
            n_jobs=1,
            cv=tuning_cv
            or CVConfig(
                strategy="stratified",
                n_splits=int(tuning.get("n_splits", 3)),
                shuffle=True,
                random_state=seed,
            ),
        )
        if grid and tuning.get("enabled", True)
        else TuningConfig(enabled=False),
        use_scaler=True,
        reducer=ReducerConfig(enabled=True, n_components=n_components, random_state=seed)
        if use_pca
        else ReducerConfig(enabled=False),
        return_estimator=return_estimator,
        metrics=list(config.get("metrics", ["accuracy"])),
        n_jobs=1,
        verbose=False,
    )


def _eval_spec(config: Mapping[str, Any]) -> dict[str, Any]:
    evals = require_config(dict(config), "evals", expected_type=list)
    target = config.get("target")
    if not target:
        return dict(evals[0])
    target_name = str(target)
    for spec in evals:
        if spec["name"] == target_name:
            return dict(spec)
    raise ValueError(f"target '{target_name}' is not one of the cohort's evals.")


def _two_conditions(config: Mapping[str, Any]) -> list[str]:
    conditions = require_config(dict(config), "conditions", expected_type=list, cast_str=True)
    if len(conditions) != 2:
        raise ValueError(f"Child-level analyses need two conditions (EO, EC); got {conditions}.")
    return conditions


@dataclass
class ChildLevelPlan:
    """Validated plan of a child-level decoding run (see ``child_level.py``)."""

    target: dict[str, Any]
    conditions: list[str]
    embedding_models: list[str]
    condition_sets: dict[str, list[str]]
    n_components: int | None
    attention: dict[str, Any]
    n_splits: int
    n_permutations: int
    random_state: int


def build_child_level_plan(config: Mapping[str, Any]) -> ChildLevelPlan:
    """Validate config into a :class:`ChildLevelPlan` (raises on bad input)."""
    conditions = _two_conditions(config)
    first, second = (c.split("_")[0] for c in conditions)
    blocks = {first, second, f"{second}-{first}"}
    condition_sets = {
        str(name): [str(c) for c in parts]
        for name, parts in require_config(dict(config), "condition_sets", dict).items()
    }
    for name, parts in condition_sets.items():
        if unknown := set(parts) - blocks:
            raise ValueError(f"condition set {name} names unknown blocks {sorted(unknown)}.")
    linear_experiment_config(config, None)  # one model, valid config
    return ChildLevelPlan(
        target=_eval_spec(config),
        conditions=conditions,
        embedding_models=require_config(
            dict(config), "embedding_models", expected_type=list, cast_str=True
        ),
        condition_sets=condition_sets,
        n_components=(config.get("reducer") or {}).get("n_components"),
        attention=dict(require_config(dict(config), "attention", expected_type=dict)),
        n_splits=int(config.get("cv", {}).get("n_splits", 5)),
        n_permutations=int(config.get("n_permutations", 1000)),
        random_state=int(config["random_state"]),
    )


@dataclass
class MedicationContrastPlan:
    """Validated plan of a medication-contrast run (see ``medication_contrast.py``)."""

    config: dict[str, Any]
    target: dict[str, Any]
    conditions: list[str]
    embedding_models: list[str]
    groups: dict[str, dict[str, list[Any]]]
    drugs: dict[str, dict[str, list[Any]]]
    covariates: list[str]
    match: list[str]
    control_ratio: int
    min_group: int
    n_draws: int
    n_repeats: int
    n_components: int | None
    random_state: int


def build_medication_contrast_plan(
    config: Mapping[str, Any], *, require_embedding_models: bool = True
) -> MedicationContrastPlan:
    """Validate config into a :class:`MedicationContrastPlan` (raises on bad input)."""
    groups = dict(require_config(dict(config), "groups", expected_type=dict))
    if missing := {"control", "unmedicated", "medicated"} - set(groups):
        raise ValueError(f"groups must define {sorted(missing)}.")
    drugs = dict(require_config(dict(config), "drugs", expected_type=dict))
    if len(drugs) != 2:
        raise ValueError(f"drugs must define two drugs; got {sorted(drugs)}.")
    linear_experiment_config(config, None)  # one model, valid config
    covariates = [str(c) for c in require_config(dict(config), "covariates", expected_type=list)]
    match = [str(c) for c in config.get("match", covariates) or []]
    if unknown := set(match) - set(covariates):
        raise ValueError(f"match names covariates {sorted(unknown)} not in covariates.")
    embedding_models = (
        require_config(dict(config), "embedding_models", expected_type=list, cast_str=True)
        if require_embedding_models
        else []
    )
    return MedicationContrastPlan(
        config=dict(config),
        target=_eval_spec(config),
        conditions=_two_conditions(config),
        embedding_models=embedding_models,
        groups=groups,
        drugs=drugs,
        covariates=covariates,
        match=match,
        control_ratio=int(config.get("control_ratio", 2)),
        min_group=int(config.get("min_group", 20)),
        n_draws=int(config.get("n_draws", 100)),
        n_repeats=int(config.get("n_repeats", 3)),
        n_components=(config.get("reducer") or {}).get("n_components"),
        random_state=int(config["random_state"]),
    )


@dataclass
class DescriptorEffectsPlan:
    """Validated plan of a descriptor-effects run (see ``descriptor_effects.py``)."""

    target: dict[str, Any]
    conditions: list[str]
    n_resamples: int
    ci: float
    equivalence_bound: float
    covariates: list[str]
    random_state: int


def build_descriptor_effects_plan(config: Mapping[str, Any]) -> DescriptorEffectsPlan:
    """Validate config into a :class:`DescriptorEffectsPlan` (raises on bad input)."""
    n_resamples = int(config.get("n_resamples", 2000))
    ci = float(config.get("ci", 0.95))
    bound = float(config.get("equivalence_bound", 0.3))
    if n_resamples < 1 or not 0.0 < ci < 1.0 or not np.isfinite(bound) or bound <= 0.0:
        raise ValueError(
            f"Invalid parameters: n_resamples={n_resamples}, ci={ci}, equivalence_bound={bound}."
        )
    covariates = config.get("covariates") or []
    if not isinstance(covariates, list):
        raise ValueError(f"covariates must be a list; got {type(covariates).__name__}.")
    return DescriptorEffectsPlan(
        target=_eval_spec(config),
        conditions=require_config(dict(config), "conditions", expected_type=list, cast_str=True),
        n_resamples=n_resamples,
        ci=ci,
        equivalence_bound=bound,
        covariates=[str(c) for c in covariates],
        random_state=int(config.get("random_state", 42)),
    )


def build_loader_args(
    config: Mapping[str, Any],
    *,
    input_mode: str,
    layout_mode: str,
    segment_duration: float | None = None,
    overlap: float | None = None,
    use_derivatives: bool | None = None,
) -> SimpleNamespace:
    """Explicit dataset-loader args for classical decoding.

    Every field is sourced via ``config.get`` with a default, so the loader no
    longer depends on inline construction inside ``run`` (mirrors the
    dim-reduction ``_run_args_from_config`` split).
    """
    if "filter_col" in config or "filter_val" in config:
        filter_col = list(config.get("filter_col", []) or [])
        filter_val = list(config.get("filter_val", []) or [])
    else:
        filters = config.get("filters", {}) or {}
        filter_col = list(filters)
        filter_val = [filters[column] for column in filters]

    return SimpleNamespace(
        input_mode=input_mode,
        reduced_source_input_mode=config.get("reduced_source_input_mode", "descriptors"),
        analysis_mode=layout_mode,
        bids_root=config.get("bids_root"),
        use_derivatives=(
            use_derivatives
            if use_derivatives is not None
            else bool(config.get("use_derivatives", True))
        ),
        task=config.get("task", "clinical"),
        segment_duration=(
            segment_duration
            if segment_duration is not None
            else float(config.get("segment_duration", 10.0))
        ),
        overlap=overlap if overlap is not None else float(config.get("overlap", 0.0)),
        units=config.get("units", "V"),
        subject_col=config.get("subject_col", "subject"),
        desc=config.get("desc", "base"),
        descriptor_table_path=config.get("descriptor_table_path"),
        descriptor_families=config.get("descriptor_families"),
        descriptor_max_abs_value=config.get("descriptor_max_abs_value", 1e12),
        location_statistic=config.get("location_statistic"),
        qc=config.get("qc"),
        embedding_derivative_root=config.get("embedding_derivative_root"),
        embedding_aggregate_by=config.get("embedding_aggregate_by"),
        embedding_model_key=config.get("embedding_model_key"),
        filter_col=filter_col,
        filter_val=filter_val,
        group_filters=config.get("group_filters"),
        matched=bool(config.get("matched", False)),
        n_jobs=config.get("n_jobs", 1),
        match_covariates=config.get("match_covariates"),
        min_windows_per_child=config.get("min_windows_per_child"),
        representation=config.get("representation", "recording"),
    )


def analysis_key(row: Mapping[str, Any] | pd.Series) -> str:
    """Canonical pipe-delimited analysis identifier for a summary row."""
    cols = (
        "variant",
        "representation",
        "analysis_mode",
        "unit_name",
        "selection_mode",
        "reduction_mode",
        "model",
    )
    return "|".join(str(row[c]) if (c in row and pd.notna(row[c])) else "" for c in cols)


__all__ = [
    "ChildLevelPlan",
    "ClassicalPlan",
    "DescriptorEffectsPlan",
    "MedicationContrastPlan",
    "analysis_key",
    "build_child_level_plan",
    "build_classical_plan",
    "build_descriptor_effects_plan",
    "build_loader_args",
    "build_medication_contrast_plan",
    "class_order_skip_reason",
    "linear_experiment_config",
    "load_condition_scope",
    "oof_predictions",
    "foundation_provenance",
    "prepare_decoding_scope",
    "resolve_decoding_paths",
    "scientific_config",
    "two_label_children",
]
