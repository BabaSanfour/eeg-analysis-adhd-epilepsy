#!/usr/bin/env python3
"""Leakage-safe classical decoding over descriptors and foundation embeddings.

The entry point stays thin, mirroring the dimensionality-reduction workflow:
``run`` normalizes the config into a :class:`ClassicalPlan`, loads each condition
scope once, enumerates the independent decoding units, and runs them through the
coco-pipe per-unit runner (optionally in parallel). All the per-unit lifecycle —
experiment assembly, resume, export, reports, record extraction — lives in
``coco_pipe.decoding`` and ``analysis.utils.decoding``.
"""

from __future__ import annotations

import argparse
import gc
import logging
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from copy import copy
from pathlib import Path
from typing import Any

import coco_pipe.report
import numpy as np
import pandas as pd
from coco_pipe.decoding import (
    CVConfig,
    DecodingUnit,
    ErasureConfig,
    ExperimentConfig,
    FeatureSelectionConfig,
    ReducerConfig,
    TuningConfig,
    correct_sweep_pvalues,
    execute_decoding_sweep_streaming,
    grouped_chance_assessment,
    load_sweep_records,
    read_sweep,
    redact_sensitive,
    safe_group_n_splits,
)
from coco_pipe.io import DataContainer, container_outline
from coco_pipe.utils import slug

from eeg_adhd_epilepsy.analysis.dataset import (
    MATCH_PAIR_COL,
    build_dataset,
    match_groups,
    pool_matched_containers_streaming,
    select_eligible,
)
from eeg_adhd_epilepsy.analysis.utils.common import (
    apply_unit_qc,
    pool_containers_streaming,
    require_config,
)
from eeg_adhd_epilepsy.analysis.utils.decoding import (
    ClassicalPlan,
    build_classical_plan,
    build_loader_args,
    prepare_decoding_scope,
    resolve_decoding_paths,
    scientific_config,
    two_label_children,
)
from eeg_adhd_epilepsy.reports.decoding import (
    descriptor_feature_metadata,
    generate_decoding_summary_report,
    generate_head_to_head_report,
)
from eeg_adhd_epilepsy.utils.config import resolve_cli_config

LOGGER = logging.getLogger(__name__)

_FS_METADATA_KEYS = {"name", "analysis_modes", "representations", "models"}
_MAX_FAILURE_REASONS_TO_LOG = 8


def _log_enumeration_failures(
    failures: list[dict[str, Any]],
    *,
    unit_count: int,
    derivative_root: Path,
) -> None:
    """Log a compact reason summary for skipped enumeration candidates."""
    if not failures:
        return

    reason_counts = Counter(str(item.get("reason", "unknown")) for item in failures)
    summary_path = derivative_root / "runs" / "run_summary.json"
    if unit_count == 0:
        LOGGER.warning(
            "No classical decoding units were enumerated; %d skip/failure record(s) "
            "will be written to %s ('skipped').",
            len(failures),
            summary_path,
        )
    else:
        LOGGER.info(
            "Classical decoding enumeration skipped %d candidate(s); details will be "
            "written to %s ('skipped').",
            len(failures),
            summary_path,
        )

    log_reason = LOGGER.warning if unit_count == 0 else LOGGER.info
    for reason, count in reason_counts.most_common(_MAX_FAILURE_REASONS_TO_LOG):
        log_reason("Enumeration skip x%d: %s", count, reason)
    remaining = len(reason_counts) - _MAX_FAILURE_REASONS_TO_LOG
    if remaining > 0:
        log_reason("Enumeration skip summary truncated; %d more reason(s).", remaining)


# ---------------------------------------------------------------------------
# Classical unit construction
# ---------------------------------------------------------------------------


def _validate_unit_data(
    X: np.ndarray,
    y: pd.Series,
    groups: pd.Series | None,
    target_name: str,
    requested_splits: int,
    is_classifier: bool = True,
    *,
    class_order: Sequence[Any] | None = None,
) -> int:
    """Validate data dimensions and class counts; return safe CV fold count."""
    if X.shape[0] == 0:
        raise ValueError(f"No valid observations for {target_name}.")
    if is_classifier:
        if class_order and y.nunique() != len(class_order):
            raise ValueError(
                f"Target '{target_name}' has {y.nunique()} of {len(class_order)} classes "
                f"(class_order={list(class_order)})."
            )
        counts = y.value_counts()
        if len(counts) < 2:
            raise ValueError(
                f"Target '{target_name}' has fewer than 2 classes: {counts.to_dict()}."
            )
        if counts.min() < 2:
            raise ValueError(
                f"Target '{target_name}' has classes with < 2 members: {counts.to_dict()}."
            )
    return safe_group_n_splits(y, groups, requested_splits)


def _nonfinite_unit_diagnostic(
    X: np.ndarray,
    *,
    feature_names: list[str],
    sample_ids: pd.Series,
    context: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return a serializable audit record when a decoding unit is non-finite.

    Descriptor loading purges non-finite rows, so reaching this guard indicates
    that a later per-unit operation created missing values.  Keep the record
    compact enough for ``runs/run_summary.json`` (``"skipped"``) while retaining
    representative feature and sample identities for targeted investigation.
    """
    nonfinite = ~np.isfinite(X)
    if not nonfinite.any():
        return None

    bad_rows = np.flatnonzero(nonfinite.any(axis=1))
    bad_columns = np.flatnonzero(nonfinite.any(axis=0))
    feature_preview = [
        feature_names[index] if index < len(feature_names) else f"feature_{index}"
        for index in bad_columns[:20]
    ]
    sample_values = sample_ids.astype(str).to_numpy()
    sample_preview = [
        sample_values[index] if index < len(sample_values) else f"row_{index}"
        for index in bad_rows[:20]
    ]
    location = ", ".join(
        f"{key}={value}" for key, value in context.items() if value is not None and value != ""
    )
    reason = (
        "Non-finite features reached decoding unit after QC "
        f"({int(nonfinite.sum())} cell(s), {len(bad_rows)} row(s), "
        f"{len(bad_columns)} feature(s))."
    )
    LOGGER.warning(
        "%s %s Offending feature(s): %s. Sample ID(s): %s.",
        reason,
        location,
        ", ".join(feature_preview),
        ", ".join(sample_preview),
    )
    return {
        **context,
        "status": "skipped",
        "reason": reason,
        "nonfinite_cell_count": int(nonfinite.sum()),
        "nonfinite_row_count": int(len(bad_rows)),
        "nonfinite_feature_count": int(len(bad_columns)),
        "nonfinite_feature_preview": "|".join(feature_preview),
        "nonfinite_sample_preview": "|".join(sample_preview),
    }


def _mode_models(
    plan: ClassicalPlan,
    analysis_mode: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Return model configs and grids explicitly enabled for one analysis mode."""
    model_configs = {
        name: model
        for name, model in plan.model_configs.items()
        if plan.model_analysis_modes.get(name) is None
        or analysis_mode in plan.model_analysis_modes[name]
    }
    model_grids = {name: grid for name, grid in plan.model_grids.items() if name in model_configs}
    return model_configs, model_grids


def _chance_assessment(
    config: Mapping[str, Any],
    analysis_mode: str,
    feature_selection: bool,
    reduced: bool = False,
):
    """Chance test of one unit, counted on recordings.

    ``chance_method`` applies to unreduced units of ``permutation_modes`` (every mode
    when unset) without feature selection; the others get the binomial test.
    """
    method = config["chance_method"]
    modes = config.get("permutation_modes")
    if method == "permutation" and (
        feature_selection or reduced or (modes is not None and analysis_mode not in modes)
    ):
        method = "binomial"
    return grouped_chance_assessment(
        method,
        n_permutations=int(config["n_permutations"]),
        store_null=bool(config["store_null_distribution"]),
        unit_column="inference_unit",
        p0="majority" if method == "binomial" else "auto",
    )


def _build_selection_units(
    plan: ClassicalPlan,
    unit: dict[str, Any],
    X: np.ndarray,
    unit_y: pd.Series,
    unit_groups: pd.Series | None,
    unit_n_splits: int,
    unit_metadata: pd.DataFrame,
    scope: str,
    target_name: str,
    analysis_mode: str,
    derivative_root: Path,
    config: Mapping[str, Any],
    model_configs: dict[str, Any],
    model_grids: dict[str, dict[str, Any]],
    random_state: int,
    overwrite: bool,
    cv_group_key: str = "group_id",
):
    """Yield transform x reduction x feature-selection decoding units."""
    inner_n_jobs = max(1, int(config.get("inner_n_jobs", 1)))
    names = [str(value) for value in unit["container"].coords.get("feature", np.arange(X.shape[1]))]
    valid_selection_specs = [
        spec
        for spec in plan.selection_specs
        if (
            not spec.get("analysis_modes")
            or analysis_mode in {str(mode) for mode in spec["analysis_modes"]}
        )
        if (
            not spec.get("representations")
            or str(config.get("representation")) in {str(r) for r in spec["representations"]}
        )
        if str(spec.get("method", "none")) == "none" or X.shape[1] > 1
    ]

    # Fold-local PCA: `reducer.n_components` is one size (mode "pca") or a list of sizes
    # (modes "pca_<n>"), each decoded next to all dimensions, in the analysis modes of
    # `reducer.analysis_modes` (every mode when unset); a size of at least the unit's
    # width is skipped.
    reductions = [("all_dimensions", None)]
    reducer_modes = plan.reducer_cfg.get("analysis_modes")
    if plan.reducer_enabled and (
        not reducer_modes or analysis_mode in {str(mode) for mode in reducer_modes}
    ):
        sizes = plan.reducer_cfg.get("n_components")
        sizes = sizes if isinstance(sizes, list) else [sizes]
        reductions += [
            ("pca" if len(sizes) == 1 else f"pca_{size}", size)
            for size in sizes
            if not (isinstance(size, int) and size >= X.shape[1])
        ]
    for transform_name in plan.transforms:
        params = dict(plan.transform_params.get(transform_name, {}))
        erasure = (
            ErasureConfig(
                enabled=True,
                method=transform_name,
                condition_column=params.pop("condition_column", None),
                params=params,
            )
            if transform_name == "leace"
            else ErasureConfig(enabled=False)
        )
        for reduction_mode, size in reductions:
            reducer = ReducerConfig(
                enabled=size is not None,
                method="pca",
                n_components=size,
                whiten=bool(plan.reducer_cfg.get("whiten", False)),
                svd_solver=plan.reducer_cfg.get("svd_solver", "auto"),
                random_state=random_state,
            )
            for selection_spec in valid_selection_specs:
                if size is not None and str(selection_spec.get("method", "none")) != "none":
                    continue
                # an entry may name the models it runs with (e.g. SFS around a fast model only)
                spec_models = selection_spec.get("models")
                unit_models = {
                    name: value
                    for name, value in model_configs.items()
                    if spec_models is None or name in spec_models
                }
                if not unit_models:
                    continue
                unit_grids = {name: g for name, g in model_grids.items() if name in unit_models}
                selection_mode = str(
                    selection_spec.get("name") or selection_spec.get("method") or "fs"
                )
                stem = (
                    f"fit_{slug(scope)}_{slug(target_name)}_{analysis_mode}_"
                    f"{slug(unit['unit_key'])}_{slug(transform_name)}_"
                    f"{slug(reduction_mode)}_{selection_mode}"
                )
                output_dir = derivative_root / "artifacts" / "fits" / stem
                context = {
                    "scope": scope,
                    "target": target_name,
                    "input_mode": plan.input_mode,
                    "analysis_mode": analysis_mode,
                    "unit_name": unit["unit_name"],
                    "unit_key": unit["unit_key"],
                    "family": unit.get("family"),
                    "subfamily": unit.get("subfamily"),
                    "selection_mode": selection_mode,
                    "embedding_model_key": (
                        str(config.get("embedding_model_key", ""))
                        if plan.input_mode == "foundation_embeddings"
                        else None
                    ),
                    "transform": transform_name,
                    "reduction_mode": reduction_mode,
                    "primary": (
                        analysis_mode == "flat"
                        and transform_name == "none"
                        and size is None
                        and selection_mode == "baseline"
                    ),
                }
                cv_config = CVConfig(
                    strategy="stratified_group_kfold",
                    n_splits=unit_n_splits,
                    shuffle=True,
                    random_state=random_state,
                    group_key=cv_group_key,
                    # epochs: every metric also as "<metric>_by_recording"
                    score_by="recording" if config.get("representation") == "epoch" else None,
                )
                tuning = (
                    TuningConfig(
                        enabled=True,
                        scoring=plan.tuning_cfg.get("scoring"),
                        search_type=plan.tuning_cfg.get("search_type", "grid"),
                        cv=CVConfig(
                            strategy="stratified_group_kfold",
                            n_splits=min(
                                int(plan.tuning_cfg.get("n_splits", 3)),
                                unit_n_splits,
                            ),
                            shuffle=True,
                            random_state=random_state,
                            group_key=cv_group_key,
                        ),
                        n_jobs=inner_n_jobs,
                        allow_nongroup_inner_cv=bool(
                            plan.tuning_cfg.get("allow_nongroup_inner_cv", False)
                        ),
                    )
                    if unit_grids and bool(plan.tuning_cfg.get("enabled", True))
                    else TuningConfig(enabled=False)
                )
                fs_kwargs = {
                    key: value
                    for key, value in selection_spec.items()
                    if key not in _FS_METADATA_KEYS
                }
                fs_config = (
                    FeatureSelectionConfig(enabled=True, cv=cv_config, **fs_kwargs)
                    if str(fs_kwargs.get("method", "none")) != "none"
                    else FeatureSelectionConfig(enabled=False)
                )
                experiment_config = ExperimentConfig(
                    task="classification",
                    tag=(
                        f"{target_name}_{analysis_mode}_{unit['unit_key']}_"
                        f"{transform_name}_{reduction_mode}_{selection_mode}"
                    ),
                    random_state=random_state,
                    models=unit_models,
                    grids=unit_grids or None,
                    cv=cv_config,
                    tuning=tuning,
                    erasure=erasure,
                    reducer=reducer,
                    feature_selection=fs_config,
                    statistical_assessment=_chance_assessment(
                        config, analysis_mode, fs_config.enabled, reduced=size is not None
                    ),
                    metrics=list(plan.metrics),
                    use_scaler=True,
                    sample_weight=config.get("sample_weight"),
                    n_jobs=inner_n_jobs,
                    verbose=bool(config["verbose"]),
                )
                yield DecodingUnit(
                    experiment_config=experiment_config,
                    X=X,
                    y=unit_y,
                    output_dir=output_dir,
                    context=context,
                    run_config={**scientific_config(config), **context},
                    groups=unit_groups,
                    feature_names=names,
                    sample_ids=unit_metadata["sample_id"].astype(str),
                    sample_metadata=unit_metadata,
                    inferential_unit=("Group_id" if cv_group_key == MATCH_PAIR_COL else "group"),
                    overwrite=overwrite,
                    include_p_values=True,
                )


def _enumerate_scope(
    plan: ClassicalPlan,
    scope: str,
    full_container: DataContainer,
    config: Mapping[str, Any],
    derivative_root: Path,
    dropped_two_labels: dict[str, int] | None = None,
):
    """Yield DecodingUnit objects or failure dicts for a single scope."""
    from coco_pipe.io import iter_analysis_units

    subject_col = str(config["subject_col"])
    session_col = str(config["session_col"])
    requested_splits = int(config["cv"]["n_splits"])
    random_state = int(config["random_state"])
    overwrite = bool(config["overwrite"])

    for eval_spec in plan.evals:
        target_name = eval_spec.get("name", eval_spec["target_col"])
        if target_name == "condition_separation" and scope != "pooled":
            continue
        try:
            target_container, y, groups, sample_metadata, _ = prepare_decoding_scope(
                full_container,
                eval_spec,
                scope=scope,
                group_col=eval_spec.get("group_col", config.get("group_col", "patient_group_id")),
                session_col=session_col,
                subject_col=subject_col,
                requested_splits=requested_splits,
            )
        except Exception as exc:
            yield {
                "scope": scope,
                "target": target_name,
                "status": "failed",
                "reason": f"{type(exc).__name__}: {exc}",
            }
            continue

        if scope == "pooled" and eval_spec.get("target_col") != "condition":
            two_labels = two_label_children(groups, y)
            if dropped_two_labels is not None:
                dropped_two_labels[target_name] = len(two_labels)
            if two_labels:
                LOGGER.warning(
                    "Pooled scope (%s): %d children with two labels left out: %s",
                    target_name,
                    len(two_labels),
                    two_labels,
                )
                keep = np.flatnonzero(~np.isin(np.asarray(groups).astype(str), two_labels))
                target_container = target_container.isel(obs=keep)
                y = np.asarray(y)[keep]
                groups = np.asarray(groups)[keep]
                sample_metadata = sample_metadata.iloc[keep].reset_index(drop=True)

        for analysis_mode in plan.analysis_modes:
            model_configs, model_grids = _mode_models(plan, analysis_mode)
            if not model_configs:
                yield {
                    "scope": scope,
                    "target": target_name,
                    "analysis_mode": analysis_mode,
                    "status": "skipped",
                    "reason": "No models are configured for this analysis mode.",
                }
                continue
            try:
                analysis_units = iter_analysis_units(
                    target_container,
                    analysis_mode,
                    "descriptors" if plan.input_mode == "descriptors" else "foundation_embeddings",
                    config.get("descriptor_families"),
                )
            except Exception as exc:
                yield {
                    "scope": scope,
                    "target": target_name,
                    "analysis_mode": analysis_mode,
                    "status": "skipped",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
                continue

            for unit in analysis_units:
                context = {
                    "scope": scope,
                    "target": target_name,
                    "analysis_mode": analysis_mode,
                    "unit_name": unit["unit_name"],
                    "unit_key": unit["unit_key"],
                    "family": unit.get("family"),
                    "subfamily": unit.get("subfamily"),
                }
                unit_container, qc_keep = apply_unit_qc(
                    target_container, unit["container"], config, unit.get("family")
                )
                if plan.input_mode == "descriptors":
                    min_windows = (
                        config.get("min_windows_per_child")
                        if config.get("representation") == "epoch"
                        else None
                    )
                    try:
                        unit_container, rows = select_eligible(
                            unit_container,
                            min_windows_per_child=min_windows,
                            matched=bool(config.get("matched", False)),
                            group_filters=config.get("group_filters"),
                            covariates=config.get("match_covariates"),
                            pooled=(scope == "pooled"),
                        )
                    except ValueError as exc:
                        yield {
                            **context,
                            "status": "skipped",
                            "reason": f"{type(exc).__name__}: {exc}",
                        }
                        continue
                    keep_indices = qc_keep[rows]
                else:
                    keep_indices = qc_keep
                unit["container"] = unit_container
                unit_y = pd.Series(y).iloc[keep_indices].reset_index(drop=True)
                unit_groups = pd.Series(groups).iloc[keep_indices].reset_index(drop=True)
                unit_metadata = sample_metadata.iloc[keep_indices].reset_index(drop=True)
                if MATCH_PAIR_COL in unit_container.coords:
                    cv_group_key = MATCH_PAIR_COL
                    cv_groups = pd.Series(
                        np.asarray(unit_container.coords[MATCH_PAIR_COL]).astype(str)
                    )
                    unit_metadata = unit_metadata.assign(**{MATCH_PAIR_COL: cv_groups.to_numpy()})
                else:
                    cv_group_key = "group_id"
                    cv_groups = unit_groups
                if unit_container.dims != ("obs", "feature"):
                    raise ValueError(
                        "Decoding units must use the ('obs', 'feature') layout; "
                        f"got {unit_container.dims}."
                    )
                X = np.asarray(unit_container.X)
                feature_names = [
                    str(value)
                    for value in unit_container.coords.get("feature", np.arange(X.shape[1]))
                ]
                nonfinite_diagnostic = _nonfinite_unit_diagnostic(
                    X,
                    feature_names=feature_names,
                    sample_ids=unit_metadata["sample_id"],
                    context=context,
                )
                if nonfinite_diagnostic is not None:
                    yield nonfinite_diagnostic
                    continue

                try:
                    unit_n_splits = _validate_unit_data(
                        X,
                        unit_y,
                        cv_groups,
                        target_name,
                        requested_splits,
                        class_order=eval_spec.get("class_order"),
                    )
                except ValueError as exc:
                    yield {
                        **context,
                        "status": "skipped",
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                    continue

                try:
                    yield from _build_selection_units(
                        plan=plan,
                        unit=unit,
                        X=X,
                        unit_y=unit_y,
                        unit_groups=cv_groups,
                        unit_n_splits=unit_n_splits,
                        unit_metadata=unit_metadata,
                        scope=scope,
                        target_name=target_name,
                        analysis_mode=analysis_mode,
                        derivative_root=derivative_root,
                        config=config,
                        model_configs=model_configs,
                        model_grids=model_grids,
                        random_state=random_state,
                        overwrite=overwrite,
                        cv_group_key=cv_group_key,
                    )
                except ValueError as exc:
                    yield {
                        "scope": scope,
                        "target": target_name,
                        "analysis_mode": analysis_mode,
                        "unit_name": unit["unit_name"],
                        "unit_key": unit["unit_key"],
                        "family": unit.get("family"),
                        "subfamily": unit.get("subfamily"),
                        "status": "skipped",
                        "reason": f"{type(exc).__name__}: {exc}",
                    }


def _classical_scope_units(
    plan: ClassicalPlan,
    scope: str,
    full_container: DataContainer,
    *,
    config: Mapping[str, Any],
    derivative_root: Path,
    failures: list[dict[str, Any]],
    dropped_two_labels: dict[str, int] | None = None,
) -> list[DecodingUnit]:
    """Build one scope's decoding units; append enumeration skips to *failures*."""
    units: list[DecodingUnit] = []
    for item in _enumerate_scope(
        plan=plan,
        scope=scope,
        full_container=full_container,
        config=config,
        derivative_root=derivative_root,
        dropped_two_labels=dropped_two_labels,
    ):
        if isinstance(item, DecodingUnit):
            units.append(item)
        else:
            failures.append(item)
    return units


def _iter_classical_unit_batches(
    plan: ClassicalPlan,
    conditions: list[str],
    loader_args: Any,
    metadata: pd.DataFrame | None,
    *,
    config: Mapping[str, Any],
    derivative_root: Path,
    failures: list[dict[str, Any]],
    enum_failures: list[dict[str, Any]],
    qc_report_results: list[tuple[str, Any]],
    stats: dict[str, int],
    run_metadata: dict[str, Any] | None = None,
) -> Iterator[list[DecodingUnit]]:
    """Yield one scope's decoding units at a time, streaming data per condition.

    Loads each condition's container lazily, builds that scope's units, yields
    them, then frees the container's data — pooling reloads each condition one at
    a time (via container_outline + loaders) rather than holding every condition
    plus pooled, and all their enumerated unit ``X`` copies, at once. Enumeration
    skips accumulate into both *failures* (persisted with runtime failures) and
    *enum_failures* (enumeration-only, for the skip-summary log), which are
    separated here because runtime failures are appended to *failures* only after
    this generator is exhausted.
    """
    run_pooled = bool(config["run_pooled"]) and len(conditions) > 1
    matched = bool(config.get("matched", False))
    # Matched descriptors load unmatched and match per unit after QC + min_windows_per_child.
    # Other matched inputs with pooled load unmatched once per condition, match each condition
    # for its scope, and match children with both conditions once for pooled.
    load_unmatched = matched and (plan.input_mode == "descriptors" or run_pooled)
    effective_args = copy(loader_args)
    if load_unmatched:
        effective_args.matched = False

    pool_outlines: list[DataContainer] = []
    pool_loaders: list[Any] = []
    for condition in conditions:
        loaded = build_dataset(effective_args, metadata, condition, target_col=None)
        if loaded.meta.get("qc_result") is not None:
            qc_report_results.append((condition, loaded.meta["qc_result"]))
        if run_pooled:
            pool_outlines.append(container_outline(loaded))
            pool_loaders.append(
                lambda args=effective_args, cond=condition: build_dataset(
                    args, metadata, cond, target_col=None
                )
            )
        scope_container = (
            match_groups(loaded, effective_args.group_filters, effective_args.match_covariates)
            if matched and plan.input_mode != "descriptors" and load_unmatched
            else loaded
        )
        n_before = len(failures)
        units = _classical_scope_units(
            plan,
            condition,
            scope_container,
            config=config,
            derivative_root=derivative_root,
            failures=failures,
        )
        enum_failures.extend(failures[n_before:])
        stats["units"] += len(units)
        yield units
        del loaded, scope_container, units
        gc.collect()

    if len(pool_outlines) > 1:
        if matched and plan.input_mode != "descriptors":
            pooled = pool_matched_containers_streaming(
                pool_outlines,
                pool_loaders,
                group_filters=effective_args.group_filters,
                covariates=effective_args.match_covariates,
                subject_col=str(config["subject_col"]),
            )
        else:
            pooled = pool_containers_streaming(pool_outlines, pool_loaders)
        n_before = len(failures)
        pooled_dropped: dict[str, int] = {}
        units = _classical_scope_units(
            plan,
            "pooled",
            pooled,
            config=config,
            derivative_root=derivative_root,
            failures=failures,
            dropped_two_labels=pooled_dropped,
        )
        if run_metadata is not None and pooled_dropped:
            run_metadata["pooled_two_label_children_dropped"] = pooled_dropped
        enum_failures.extend(failures[n_before:])
        stats["units"] += len(units)
        yield units
        del pooled, units

    del pool_outlines, pool_loaders
    gc.collect()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _classical_primary_mask(frame: pd.DataFrame) -> pd.Series:
    """Successful flat-baseline rows — the primary classical result."""
    if not {"status", "primary"}.issubset(frame.columns):
        return pd.Series(False, index=frame.index)
    return (frame["status"] == "success") & frame["primary"].fillna(False).astype(bool)


def run(config: dict[str, Any]) -> Path:
    config = {
        "session_col": "session",
        "n_jobs": -1,
        "verbose": True,
        "overwrite": False,
        "report_asset_urls": "inline",
        "write_shared_comparison_report": True,
        **config,
    }
    plan = build_classical_plan(config)
    (
        bids_root,
        derivative_root,
        report_root,
        metadata,
        config_hash,
        reports_root,
        dataset_name_slug,
    ) = resolve_decoding_paths(config, input_mode=plan.input_mode)
    compare_only = bool(config.get("compare_only", False))
    reports_only = bool(config.get("reports_only", False))

    if not compare_only:
        conditions = require_config(config, "conditions", expected_type=list, cast_str=True)
        loader_args = build_loader_args(
            config,
            input_mode=plan.input_mode,
            layout_mode="flat",
        )
        qc_report_results: list[tuple[str, Any]] = []

        if reports_only:
            records = load_sweep_records(derivative_root)
            for condition in conditions:
                container = build_dataset(loader_args, metadata, condition, target_col=None)
                if container.meta.get("qc_result") is not None:
                    qc_report_results.append((condition, container.meta["qc_result"]))
                del container
                gc.collect()
        else:
            failures: list[dict[str, Any]] = []
            enum_failures: list[dict[str, Any]] = []
            stats = {"units": 0}
            run_metadata: dict[str, Any] = {
                "dataset_name": config["dataset_name"],
                "input_mode": plan.input_mode,
                "config_hash": config_hash,
                "run_variant": derivative_root.name,
            }
            records, _ = execute_decoding_sweep_streaming(
                _iter_classical_unit_batches(
                    plan,
                    conditions,
                    loader_args,
                    metadata,
                    config=config,
                    derivative_root=derivative_root,
                    failures=failures,
                    enum_failures=enum_failures,
                    qc_report_results=qc_report_results,
                    stats=stats,
                    run_metadata=run_metadata,
                ),
                failures,
                config=config,
                output_root=derivative_root,
                primary_mask=_classical_primary_mask,
                reallocate_inner_jobs=True,
                frame_post=lambda frame: (
                    correct_sweep_pvalues(frame) if "p_value" in frame else frame
                ),
                run_metadata=run_metadata,
            )
            _log_enumeration_failures(
                enum_failures,
                unit_count=stats["units"],
                derivative_root=derivative_root,
            )

        sweep = read_sweep(derivative_root)
        if config.get("detailed_unit_reports", False):
            feature_metadata = (
                descriptor_feature_metadata(config) if plan.input_mode == "descriptors" else None
            )
            coco_pipe.report.render_unit_reports(
                sweep,
                report_root / "units",
                modes=config.get("detailed_unit_report_modes", ["flat"]),
                feature_metadata=feature_metadata,
                asset_urls=config["report_asset_urls"],
                title_fn=lambda record: (
                    f"{record.get('target')}: {record.get('analysis_mode')}/"
                    f"{record.get('unit_name')} ({record.get('selection_mode')})"
                ),
            )
        generate_decoding_summary_report(
            report_root / "dataset_summary.html",
            records,
            sweep=sweep,
            title=f"Classical Decoding: {config['dataset_name']}",
            config=redact_sensitive(config),
            qc_results=qc_report_results,
        )

    if compare_only or config["write_shared_comparison_report"]:
        alignment_diagnostics_population = (
            str(config["alignment_diagnostics_population"])
            if plan.input_mode == "foundation_embeddings"
            and config.get("alignment_diagnostics_population")
            else None
        )
        generate_head_to_head_report(
            bids_root=bids_root,
            reports_root=reports_root,
            dataset_name=dataset_name_slug,
            derivative_root=config.get("derivative_root"),
            asset_urls=config["report_asset_urls"],
            alignment_diagnostics_cohort_name=(
                str(config["dataset_name"]) if alignment_diagnostics_population else None
            ),
            alignment_diagnostics_population=alignment_diagnostics_population,
            generate_foundation_transform_report=(plan.input_mode == "foundation_embeddings"),
            variance_diagnostics_root=config.get("variance_diagnostics_root"),
            desc=config.get("desc", "base"),
        )
    return derivative_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort_config",
        required=True,
        help="Cohort/dataset config: subjects + clinical question (configs/cohorts/).",
    )
    parser.add_argument(
        "--matched",
        action="store_true",
        help="Match the groups on sex, age and the cohort's match_covariates; "
        "writes to <dataset_name>_matched.",
    )
    parser.add_argument(
        "--analysis_config",
        required=True,
        help=(
            "Analysis/method config: models, cv, feature_selection "
            "(configs/analyses/decoding/classical.yaml)."
        ),
    )
    parser.add_argument("--bids_root", default=None, help="Override BIDS root (else from config).")
    parser.add_argument(
        "--desc",
        default="base",
        help=(
            "Epoch variant of the preproc derivative: base (every epoch) or baserejected "
            "(epochs overlapping a BAD_ annotation dropped)."
        ),
    )
    parser.add_argument("--metadata", default=None, help="Override the participants.tsv path.")
    parser.add_argument("--n_jobs", type=int, default=None, help="Override worker count.")
    parser.add_argument(
        "--inner_n_jobs",
        type=int,
        default=None,
        help="Parallel workers inside each decoding unit (default: 1).",
    )
    parser.add_argument("--reports_root", default=None, help="Override reports root (else config).")
    parser.add_argument(
        "--derivative_root",
        default=None,
        help="Custom decoding output root, independent of the input BIDS root.",
    )
    parser.add_argument(
        "--variance_diagnostics_root",
        default=None,
        help="Variance-diagnostics root the comparison report reads (default: next to BIDS).",
    )
    parser.add_argument(
        "--descriptor_table_path",
        default=None,
        help="Descriptor table path (dataset path; supply here rather than in the config).",
    )
    parser.add_argument(
        "--embedding_derivative_root",
        default=None,
        help="Foundation embedding root for saved-embedding decoding.",
    )
    parser.add_argument(
        "--embedding_model_key",
        default=None,
        help="Foundation model key for saved-embedding decoding.",
    )
    parser.add_argument(
        "--representation",
        choices=["epoch", "recording"],
        default=None,
        help="Representation granularity to decode: epoch or recording.",
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override the config's overwrite flag.",
    )
    parser.add_argument(
        "--reports-only",
        dest="reports_only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Regenerate reports from the saved runs/ inventory without refitting.",
    )
    parser.add_argument(
        "--compare_only",
        action="store_true",
        help="Skip decoding and regenerate only the head-to-head comparison report.",
    )
    parser.add_argument(
        "--write-shared-comparison-report",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write the cohort-level comparison after this run.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = resolve_cli_config(
        cohort_config=args.cohort_config,
        analysis_config=args.analysis_config,
        matched=args.matched,
        bids_root=args.bids_root,
        desc=args.desc,
        metadata=args.metadata,
        n_jobs=args.n_jobs,
        inner_n_jobs=args.inner_n_jobs,
        reports_root=args.reports_root,
        derivative_root=args.derivative_root,
        variance_diagnostics_root=args.variance_diagnostics_root,
        descriptor_table_path=args.descriptor_table_path,
        embedding_derivative_root=args.embedding_derivative_root,
        embedding_model_key=args.embedding_model_key,
        overwrite=args.overwrite,
        representation=args.representation,
        reports_only=args.reports_only,
        compare_only=args.compare_only,
        write_shared_comparison_report=args.write_shared_comparison_report,
    )
    run(config)


if __name__ == "__main__":
    main()
