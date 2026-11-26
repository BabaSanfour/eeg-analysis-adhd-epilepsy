#!/usr/bin/env python3
"""Checkpointed dimensionality-reduction analysis for EEG data."""

from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.dim_reduction import (
    EVAL_RUN_KEY_FIELDS,
    FIT_METRIC_COLUMNS,
    FIT_RUN_KEY_FIELDS,
    POOLED_CONDITION,
    build_availability_record,
    build_eval_request,
    build_fit_request,
    parse_eval_specs,
    run_eval,
    run_fit_group,
    valid_component_sweep,
    write_run_status,
)
from coco_pipe.io import (
    DataContainer,
    fingerprint_container,
    iter_analysis_units,
    read_json,
    write_json,
)
from coco_pipe.utils import resolve_n_jobs, slug, stable_hash
from joblib import Parallel, delayed, parallel_backend
from threadpoolctl import threadpool_info

from eeg_adhd_epilepsy.analysis.dataset import build_dataset
from eeg_adhd_epilepsy.analysis.utils.common import (
    apply_family_qc_mask,
    families_for_analysis_unit,
    pool_containers,
    require_config,
)
from eeg_adhd_epilepsy.analysis.utils.dim_reduction import (
    DEFAULT_DIM_REDUCTION_SELECTION_METRIC,
    DIM_REDUCTION_EVAL_METRIC_COLUMNS,
    _load_run,
    _selection_config,
    build_and_validate_mode_specs,
    build_input_signature,
    build_output_root,
    build_run_config_payload,
    group_fit_requests,
    scale_features,
    validate_inputs,
)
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
from eeg_adhd_epilepsy.reports._common import AlignmentDiagnosticsSpec
from eeg_adhd_epilepsy.reports.dim_reduction import (
    collect_mode_leaderboard,
    generate_dataset_report,
    generate_rollup_report,
)
from eeg_adhd_epilepsy.utils.artifacts import freeze_config_used
from eeg_adhd_epilepsy.utils.config import resolve_cli_config
from eeg_adhd_epilepsy.utils.constants import DEFAULT_ANALYSIS_CONDITIONS

logger = logging.getLogger(__name__)
DEFAULT_CONDITIONS = list(DEFAULT_ANALYSIS_CONDITIONS)
RUN_INVENTORY_FLUSH_SIZE = 100
DEFAULT_REDUCER_PARAMS = {"UMAP": {"n_jobs": 1}}


def _collect_scope_fit_requests(
    scope: str,
    condition: str,
    container,
    args,
    reducer_dims: dict[str, list[int]],
    output_root: Path,
    unit_containers_by_key: dict,
    data_availability: list,
) -> list[dict[str, Any]]:
    """Enumerate analysis units and build fit requests for one scope/condition pair."""
    requests: list[dict[str, Any]] = []
    num_skipped = 0
    if args.input_mode == "raw" and args.analysis_mode == "flat":
        # Raw epochs load as (obs, channel, time); a flat unit is one vector per row.
        container = container.flatten(preserve="obs")
    for unit_spec in iter_analysis_units(
        container,
        args.analysis_mode,
        args.input_mode,
        args.descriptor_families,
    ):
        families = families_for_analysis_unit(
            container,
            unit_spec,
            args.descriptor_families,
        )
        unit_container, _ = apply_family_qc_mask(
            unit_spec["container"],
            families,
            args.qc,
        )
        if unit_container.dims != ("obs", "feature"):
            raise ValueError(
                "Dimensionality-reduction units must use the "
                f"('obs', 'feature') layout; got {unit_container.dims}."
            )
        # Scaled after QC, on exactly the rows and features the reducer will see.
        unit_container = scale_features(unit_container, getattr(args, "scaling", None))
        unit_spec = {**unit_spec, "container": unit_container}
        unit_containers_by_key[(scope, condition, unit_spec["unit_key"])] = unit_container
        X = np.asarray(unit_container.X)
        requested = sorted({n for dims in reducer_dims.values() for n in dims})
        valid_components = valid_component_sweep(unit_container, requested)
        data_availability.append(
            build_availability_record(
                scope=scope,
                condition=condition,
                unit_spec=unit_spec,
                container=unit_container,
                requested_components=requested,
                valid_components=valid_components,
            )
        )
        if not valid_components:
            logger.warning(
                "Skipping %s/%s: no valid n_components for matrix shape %s.",
                condition,
                unit_spec["unit_name"],
                tuple(X.shape),
            )
            continue
        input_signature = build_input_signature(args, unit_spec)
        container_signature = fingerprint_container(unit_container)

        for reducer_name, n_components in (
            (reducer, n) for reducer, dims in reducer_dims.items() for n in dims
        ):
            if n_components not in valid_components:
                continue
            request = build_fit_request(
                container=unit_container,
                scope=scope,
                condition=condition,
                unit_spec=unit_spec,
                reducer=reducer_name,
                n_components=int(n_components),
                input_signature=input_signature,
                output_root=output_root,
                overwrite=bool(args.overwrite),
                subject_col=args.subject_col,
                container_signature=container_signature,
                reducer_params=dict(getattr(args, "reducer_params", {}).get(reducer_name, {})),
            )
            if request["out_path"].exists() and not request["overwrite"]:
                num_skipped += 1
            else:
                logger.info(
                    "Fitting %s/%s/%s/%s/n%d",
                    condition,
                    args.analysis_mode,
                    unit_spec["unit_name"],
                    reducer_name,
                    int(n_components),
                )
            requests.append(request)

    if num_skipped > 0:
        logger.info(
            "Skipped %d existing fit(s) for %s condition '%s'.",
            num_skipped,
            scope,
            condition,
        )

    return requests


def _get_base_container(
    base_cache: dict[tuple[str, str, str], Any],
    args: Any,
    *,
    condition: str,
    meta_df: Any,
    load_mode: str,
    representation: str,
) -> DataContainer:
    """Load (and cache) one condition's base container in a shared layout.

    Descriptor and foundation inputs load a single layout that every analysis
    mode re-slices, so the cache turns an N-mode sweep into one load per
    condition instead of N. Cached load failures re-raise without retrying.
    """
    key = (condition, representation, load_mode)
    if key in base_cache:
        cached = base_cache[key]
        if isinstance(cached, Exception):
            raise cached
        return cached
    try:
        container = build_dataset(
            args,
            meta_df,
            condition,
            target_col=None,
            analysis_mode=load_mode,
            representation=representation,
        )
    except Exception as exc:
        base_cache[key] = exc
        raise
    base_cache[key] = container
    return container


def _iter_shared_memory_batch(
    tasks: list[Any],
    worker_fn: Any,
    max_workers: int,
) -> Any:
    """Yield fit/eval results as workers finish without duplicating large arrays."""
    if not tasks:
        return
    if max_workers == 1 or len(tasks) <= 1:
        for task in tasks:
            yield worker_fn(task)
        return
    # threadpoolctl's dl_iterate_phdr-based library scan (triggered by every
    # sklearn .fit() call, to keep BLAS/OpenMP from oversubscribing) does its
    # first-use imports lazily. Dozens of freshly spawned threading-backend
    # workers hitting that for the first time simultaneously pile up on
    # Python's per-module import lock and can stall for hours. Paying that
    # import cost once here, from the main thread, before any worker starts,
    # means workers hit an already-cached import instead of racing on it.
    threadpool_info()
    with parallel_backend("threading"):
        yield from Parallel(
            n_jobs=min(max_workers, len(tasks)),
            return_as="generator_unordered",
        )(delayed(worker_fn)(task) for task in tasks)


def _run_shared_memory_batch(
    tasks: list[Any],
    worker_fn: Any,
    max_workers: int,
) -> list[Any]:
    """Return a materialized shared-memory batch (kept for small callers/tests)."""
    return list(_iter_shared_memory_batch(tasks, worker_fn, max_workers))


def _update_runs_bulk(
    path: Path,
    records: list[dict[str, Any]],
    *,
    key_fields: tuple[str, ...],
) -> None:
    """Upsert a batch of inventory records with one read/sort/write cycle."""
    if not records:
        return
    existing = read_json(path) if path.exists() else []
    if not isinstance(existing, list):
        raise ValueError(f"Expected list payload in {path}.")

    by_key = {tuple(record.get(field) for field in key_fields): dict(record) for record in existing}
    for record in records:
        by_key[tuple(record.get(field) for field in key_fields)] = dict(record)

    sort_fields = (
        *key_fields,
        "scope",
        "condition",
        "analysis_mode",
        "family",
        "unit_name",
        "reducer",
        "n_components",
    )
    merged = sorted(
        by_key.values(),
        key=lambda record: tuple(str(record.get(field, "")) for field in sort_fields),
    )
    write_json(path, merged, indent=2)


def _fit_progress_label(record: dict[str, Any]) -> str:
    """Return a compact fit label for worker-completion logging."""
    return (
        "/".join(
            str(record.get(field, ""))
            for field in ("condition", "analysis_mode", "unit_name", "reducer")
        )
        + f"/n{record.get('n_components', '')}"
    )


def _run_lazy_eval_request(request: dict[str, Any]) -> dict[str, Any]:
    """Load one fit artifact only when its evaluation worker starts.

    ``build_eval_request`` materializes the stored embedding, so calling it while
    enumerating every fit/eval pair retains thousands of embeddings at once.
    Keeping only its lightweight arguments in the outer queue bounds resident
    embedding memory by the worker count instead.
    """
    return run_eval(**build_eval_request(**request), errors="raise")


def execute_analysis_mode(
    *,
    args: Any,
    mode: str,
    representation: str,
    reducer_dims: dict[str, list[int]],
    meta_df: Any,
    eval_specs: list[dict[str, Any]],
    resolved_n_jobs: int,
    bids_root: Path,
    base_cache: dict[tuple[str, str, str], Any],
    base_load_mode: str,
    reports_root: Path,
) -> dict[str, Any]:
    """Run one analysis mode end-to-end (fits, evals, per-mode report) and report back."""
    args.analysis_mode = mode
    args.representation = representation
    reducers = list(reducer_dims)

    run_config = build_run_config_payload(args, reducers, eval_specs)
    args.run_config_hash = stable_hash(run_config, length=12)

    output_root = build_output_root(bids_root, args, mode, representation)
    run_variant = args.run_variant
    output_dataset_name = slug(args.run_label)
    output_root.mkdir(parents=True, exist_ok=True)
    runs_dir = output_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    config_snapshot = {
        key: value for key, value in vars(args).items() if key not in ("config", "scope")
    }
    if eval_specs:
        config_snapshot["evals"] = eval_specs
    freeze_config_used(config_snapshot, output_root, overwrite=True)
    # A --scope job keeps its own inventory; the reports job merges them.
    suffix = f"_{slug(args.scope)}" if args.scope else ""
    fit_runs_path = runs_dir / f"fit_runs{suffix}.json"
    eval_runs_path = runs_dir / f"eval_runs{suffix}.json"
    run_summary_path = runs_dir / "run_summary.json"
    if args.reports_only:
        for name in ("fit_runs", "eval_runs"):
            parts = sorted(runs_dir.glob(f"{name}_*.json"))
            if parts:
                write_json(
                    runs_dir / f"{name}.json",
                    [record for part in parts for record in read_json(part)],
                    indent=2,
                )
    elif args.overwrite or not eval_runs_path.exists():
        # The eval inventory is the evals' only copy: a resume keeps it.
        write_json(fit_runs_path, [], indent=2)
        write_json(eval_runs_path, [], indent=2)

    base_containers_by_scope: dict[tuple[str, str], DataContainer] = {}
    unit_containers_by_key: dict[tuple[str, str, str], DataContainer] = {}
    data_availability: list[dict[str, Any]] = []
    dataset_stats: list[dict[str, Any]] = []
    report_path: Path | None = None
    fatal_error: str | None = None
    leaderboard = None
    try:
        if args.reports_only:
            if not fit_runs_path.exists():
                raise FileNotFoundError(
                    f"--reports-only requested but {fit_runs_path} does not exist."
                )
            fit_runs = read_json(fit_runs_path)
        fit_requests: list[dict[str, Any]] = []
        pooled_needed = args.run_pooled and args.scope in (None, POOLED_CONDITION)
        loaded = args.conditions if args.scope is None or pooled_needed else [args.scope]
        for condition in loaded:
            logger.info(
                "Loading input for condition '%s' (%s / %s).",
                condition,
                args.input_mode,
                mode,
            )
            base_container = _get_base_container(
                base_cache,
                args,
                condition=condition,
                meta_df=meta_df,
                load_mode=base_load_mode,
                representation=representation,
            )
            base_containers_by_scope[("condition", condition)] = base_container
            # The reports job loads the inputs only for the cohort summary.
            if args.reports_only or args.scope not in (None, condition):
                continue
            fit_requests.extend(
                _collect_scope_fit_requests(
                    "condition",
                    condition,
                    base_container,
                    args,
                    reducer_dims,
                    output_root,
                    unit_containers_by_key,
                    data_availability,
                )
            )

        if pooled_needed:
            source_containers = [
                base_containers_by_scope[("condition", cond)] for cond in args.conditions
            ]
            pooled_container = pool_containers(source_containers)
            base_containers_by_scope[("pooled", POOLED_CONDITION)] = pooled_container
            if not args.reports_only:
                fit_requests.extend(
                    _collect_scope_fit_requests(
                        "pooled",
                        POOLED_CONDITION,
                        pooled_container,
                        args,
                        reducer_dims,
                        output_root,
                        unit_containers_by_key,
                        data_availability,
                    )
                )

        if not args.reports_only:
            logger.info(
                "Queued %d fit request(s) across %d loaded scope(s) for mode '%s'.",
                len(fit_requests),
                len(base_containers_by_scope),
                mode,
            )
            fit_groups = group_fit_requests(fit_requests)
            fit_runs = []
            fit_inventory_buffer: list[dict[str, Any]] = []
            completed_fits = 0
            try:
                for group_records in _iter_shared_memory_batch(
                    fit_groups,
                    lambda group: run_fit_group(group, errors="raise"),
                    resolved_n_jobs,
                ):
                    for record in group_records:
                        fit_runs.append(record)
                        fit_inventory_buffer.append(record)
                        completed_fits += 1
                        logger.info(
                            "Completed fit %d/%d: %s [%s]",
                            completed_fits,
                            len(fit_requests),
                            _fit_progress_label(record),
                            record.get("status", "unknown"),
                        )
                    if len(fit_inventory_buffer) >= RUN_INVENTORY_FLUSH_SIZE:
                        _update_runs_bulk(
                            fit_runs_path,
                            fit_inventory_buffer,
                            key_fields=FIT_RUN_KEY_FIELDS,
                        )
                        fit_inventory_buffer.clear()
            finally:
                _update_runs_bulk(
                    fit_runs_path,
                    fit_inventory_buffer,
                    key_fields=FIT_RUN_KEY_FIELDS,
                )

            if eval_specs:
                # Evals already in the inventory are done (it is their only copy).
                done = {
                    tuple(record.get(field) for field in EVAL_RUN_KEY_FIELDS)
                    for record in read_json(eval_runs_path)
                    if record.get("status") == "success"
                }
                eval_requests: list[dict[str, Any]] = []
                for fit_record in fit_runs:
                    unit_container = unit_containers_by_key[
                        (
                            fit_record["scope"],
                            fit_record["condition"],
                            fit_record["unit_key"],
                        )
                    ]
                    for eval_spec in eval_specs:
                        # The condition_separation eval is only meaningful for pooled scopes.
                        if (
                            eval_spec["name"] == "condition_separation"
                            and fit_record["scope"] != "pooled"
                        ):
                            continue
                        key = (
                            fit_record["fit_id"],
                            eval_spec["name"],
                            eval_spec["target_col"],
                            eval_spec["group_col"],
                        )
                        if key in done:
                            continue
                        # Keep the queue lightweight. build_eval_request loads the
                        # full embedding artifact, so defer it to the worker rather
                        # than retaining one copy for every fit/eval pair here.
                        eval_requests.append(
                            {
                                "fit_record": fit_record,
                                "eval_spec": eval_spec,
                                "container": unit_container,
                                "output_root": output_root,
                            }
                        )
                logger.info("Queued %d eval request(s) for mode '%s'.", len(eval_requests), mode)
                eval_inventory_buffer: list[dict[str, Any]] = []
                completed_evals = 0
                try:
                    for record in _iter_shared_memory_batch(
                        eval_requests,
                        _run_lazy_eval_request,
                        resolved_n_jobs,
                    ):
                        eval_inventory_buffer.append(record)
                        completed_evals += 1
                        logger.info(
                            "Completed eval %d/%d: %s/%s [%s]",
                            completed_evals,
                            len(eval_requests),
                            _fit_progress_label(record),
                            record.get("eval_name", ""),
                            record.get("status", "unknown"),
                        )
                        if len(eval_inventory_buffer) >= RUN_INVENTORY_FLUSH_SIZE:
                            _update_runs_bulk(
                                eval_runs_path,
                                eval_inventory_buffer,
                                key_fields=EVAL_RUN_KEY_FIELDS,
                            )
                            eval_inventory_buffer.clear()
                finally:
                    _update_runs_bulk(
                        eval_runs_path,
                        eval_inventory_buffer,
                        key_fields=EVAL_RUN_KEY_FIELDS,
                    )

        if not fit_runs:
            raise RuntimeError(
                f"No fit runs found in {fit_runs_path}. "
                "Dim reduction produced no successful fit inventory."
            )
        if args.scope:
            return {"analysis_mode": mode, "representation": representation, "scope": args.scope}

        if base_containers_by_scope:
            import pandas as pd

            for (scope, condition), container in base_containers_by_scope.items():
                stat = {
                    "scope": scope,
                    "condition": condition,
                    "loaded_observations": int(
                        container.meta.get("loaded_obs", container.X.shape[0])
                    ),
                    "samples_used": int(container.X.shape[0]),
                }
                if hasattr(args, "subject_col") and args.subject_col in container.coords:
                    stat["unique_subjects"] = int(
                        pd.Index(
                            np.asarray(container.coords[args.subject_col]).astype(str)
                        ).nunique()
                    )
                if "recording_id" in container.coords:
                    stat["unique_recordings"] = int(
                        pd.Index(np.asarray(container.coords["recording_id"]).astype(str)).nunique()
                    )
                dataset_stats.append(stat)

        report = generate_dataset_report(
            args=args,
            output_root=output_root,
            fit_runs_path=fit_runs_path,
            eval_runs_path=eval_runs_path,
            reducers=reducers,
            meta_df=meta_df,
            containers_by_scope=base_containers_by_scope,
            dataset_stats=dataset_stats,
            eval_specs=eval_specs,
            pooled_condition=POOLED_CONDITION,
        )
        summary_dir = summary_report_dir(reports_root, ReportStage.DIM_REDUCTION, create=True)
        summary_dir = summary_dir / output_dataset_name
        summary_dir.mkdir(parents=True, exist_ok=True)
        report_path = summary_dir / f"{run_variant}_dataset_summary.html"
        report.save(report_path)
        logger.info("Report saved to: %s", report_path)
        leaderboard = collect_mode_leaderboard(
            args=args,
            fit_runs_path=fit_runs_path,
            eval_runs_path=eval_runs_path,
            reducers=reducers,
            pooled_condition=POOLED_CONDITION,
        )
        if leaderboard is not None and not leaderboard.empty:
            leaderboard.to_json(runs_dir / "leaderboard.json", orient="records")
    except Exception as exc:
        fatal_error = str(exc)
        raise
    finally:
        # A --scope job leaves the run-level files to the reports job.
        if not args.scope:
            run_summary_path.parent.mkdir(parents=True, exist_ok=True)
            write_run_status(
                output_root,
                fit_runs_path,
                eval_runs_path,
                run_summary_path=run_summary_path,
                fatal_error=fatal_error,
                report_path=report_path,
                run_metadata={
                    "dataset_name": args.dataset_name,
                    "run_label": args.run_label,
                    "input_mode": args.input_mode,
                    "analysis_mode": mode,
                    "representation": representation,
                    "run_variant": run_variant,
                    "run_config_hash": args.run_config_hash,
                    "output_dataset_name": output_dataset_name,
                    "conditions_requested": list(args.conditions),
                    "subjects_resolved": (
                        len(base_containers_by_scope[("condition", args.conditions[0])].ids)
                        if args.conditions
                        and ("condition", args.conditions[0]) in base_containers_by_scope
                        else 0
                    ),
                    "data_availability": data_availability,
                    "dataset_stats": dataset_stats,
                },
            )
    return {
        "analysis_mode": mode,
        "representation": representation,
        "input_mode": args.input_mode,
        "run_variant": run_variant,
        "report_path": str(report_path) if report_path else None,
        "leaderboard": leaderboard,
    }


def _run_args_from_config(config: dict[str, Any]) -> SimpleNamespace:
    """Build the per-run args namespace from the merged cohort+analysis config.

    Every field is sourced via ``config.get`` with a default — the run no longer
    depends on argparse defaults (mirrors ``classical_decoding.run``). Per-mode
    fields (``analysis_mode``, ``representation``) and derived provenance
    (``run_config_hash``, ``run_variant``, ``run_label``) are set later at runtime.
    """
    return SimpleNamespace(
        # Identity / selection
        dataset_name=config.get("dataset_name"),
        run_label=config.get("run_label"),
        conditions=list(config.get("conditions", DEFAULT_CONDITIONS)),
        subjects=config.get("subjects"),
        subject_col=config.get("subject_col", "subject"),
        run_pooled=bool(config.get("run_pooled", False)),
        selection_metric=config.get("selection_metric", DEFAULT_DIM_REDUCTION_SELECTION_METRIC),
        selection_eval_name=config.get("selection_eval_name"),
        # Input mode + dataset loading
        input_mode=config.get("input_mode", "raw"),
        reduced_source_input_mode=config.get("reduced_source_input_mode", "descriptors"),
        analysis_mode=config.get("analysis_mode", "flat"),
        representation=config.get("representation", ""),
        bids_root=config.get("bids_root"),
        metadata=config.get("metadata"),
        use_derivatives=bool(config.get("use_derivatives", True)),
        task=config.get("task", "clinical"),
        segment_duration=float(config.get("segment_duration", 60.0)),
        overlap=float(config.get("overlap", 0.0)),
        desc=config.get("desc", "base"),
        units=config.get("units"),
        # Descriptors
        descriptor_table_path=config.get("descriptor_table_path"),
        descriptor_families=config.get("descriptor_families"),
        descriptor_max_abs_value=config.get("descriptor_max_abs_value"),
        location_statistic=config.get("location_statistic"),
        # Foundation embeddings
        embedding_derivative_root=config.get("embedding_derivative_root"),
        derivative_root=config.get("derivative_root"),
        embedding_aggregate_by=config.get("embedding_aggregate_by"),
        embedding_model_key=config.get("embedding_model_key"),
        # Filtering / balancing
        filter_col=list(config.get("filter_col", []) or []),
        filter_val=list(config.get("filter_val", []) or []),
        group_filters=config.get("group_filters"),
        matched=bool(config.get("matched", False)),
        match_covariates=config.get("match_covariates"),
        # Reduction plan (per-mode sweep overrides happen in execute_analysis_mode)
        analysis_modes=config.get("analysis_modes"),
        scope=config.get("scope"),
        # Execution / reporting
        n_jobs=config.get("n_jobs", 1),
        reducer_params={
            **{name: dict(params) for name, params in DEFAULT_REDUCER_PARAMS.items()},
            **{
                str(name): dict(params)
                for name, params in (config.get("reducer_params", {}) or {}).items()
            },
        },
        overwrite=bool(config.get("overwrite", False)),
        reports_only=bool(config.get("reports_only", False)),
        reports_root=config.get("reports_root"),
        qc=config.get("qc", {}),
        scaling=config.get("scaling"),
        interactive=bool(config.get("interactive", False)),
        color_by="subject",
    )


def compare_cohort(
    dim_root: Path,
    dataset_name: str,
    reports_root: Path,
    embedding_model_key: str | None = None,
    bids_root: str | Path | None = None,
    alignment_diagnostics_cohort_name: str | None = None,
    alignment_diagnostics_population: str | None = None,
    variance_diagnostics_root: str | Path | None = None,
    desc: str = "base",
) -> Path | None:
    """Render one cohort comparison and any explicitly requested diagnostics.

    ``dataset_name`` identifies the reduction-run directory and report label.
    The diagnostics assessment uses the separate exact cohort identity in
    ``alignment_diagnostics_cohort_name``; no BIDS root or cohort name is
    reconstructed from output paths.
    """
    cohort_dir = dim_root / slug(dataset_name)
    if not cohort_dir.is_dir():
        raise FileNotFoundError(f"No dim-reduction runs under {cohort_dir}.")

    run_dirs = sorted(
        path.parent.parent for path in cohort_dir.glob("foundation_*/runs/leaderboard.json")
    )
    summaries: list[dict[str, Any]] = []
    selection_metric, selection_eval_name = DEFAULT_DIM_REDUCTION_SELECTION_METRIC, None
    for run_dir in run_dirs:
        summary = _load_run(run_dir)
        if summary is None:
            continue
        leaderboard = summary["leaderboard"].copy()
        model_keys = leaderboard["model"].astype(str)
        aligned = model_keys.str.contains("_align-", regex=False)
        leaderboard.loc[~aligned, "transform"] = "none"
        leaderboard.loc[aligned, "transform"] = model_keys[aligned].str.split("_align-", n=1).str[1]
        leaderboard.loc[aligned, "model"] = model_keys[aligned].str.split("_align-", n=1).str[0]
        summary["leaderboard"] = leaderboard
        summaries.append(summary)
        selection_metric, selection_eval_name = _selection_config(run_dir)

    if not summaries:
        logger.warning("No foundation leaderboards under %s; nothing to compare.", cohort_dir)
        return None

    args = SimpleNamespace(
        run_label=dataset_name,
        dataset_name=dataset_name,
        input_mode="foundation_embeddings",
        selection_metric=selection_metric,
        selection_eval_name=selection_eval_name,
    )
    if alignment_diagnostics_population and variance_diagnostics_root is None and bids_root is None:
        raise ValueError(
            "Alignment diagnostics need variance_diagnostics_root or bids_root to find them."
        )
    alignment_diagnostics = (
        AlignmentDiagnosticsSpec(
            base_model_key=embedding_model_key,
            cohort_name=alignment_diagnostics_cohort_name,
            population=alignment_diagnostics_population,
            root=(
                Path(variance_diagnostics_root)
                if variance_diagnostics_root is not None
                else get_results_root(Path(bids_root), ResultStage.VARIANCE_DIAGNOSTICS)
            ),
            desc=desc,
        )
        if alignment_diagnostics_population
        else None
    )
    report = generate_rollup_report(
        args=args,
        summaries=summaries,
        alignment_diagnostics=alignment_diagnostics,
    )

    out_dir = summary_report_dir(reports_root, ReportStage.DIM_REDUCTION, create=True) / slug(
        dataset_name
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "foundation_model_comparison.html"
    report.save(out_path)

    merged = pd.concat([summary["leaderboard"] for summary in summaries], ignore_index=True)
    merged.to_csv(out_dir / "foundation_model_comparison.csv", index=False)
    logger.info(
        "Cross-model comparison for %s: %d run(s) -> %s",
        dataset_name,
        len(summaries),
        out_path,
    )
    return out_path


def run(config: dict[str, Any]) -> None:
    """Run the full dimensionality-reduction sweep from a merged config dict."""
    bids_root = Path(config["bids_root"]).expanduser()

    if config.get("compare_only"):
        dim_root = (
            Path(config["derivative_root"]).expanduser()
            if config.get("derivative_root")
            else get_results_root(bids_root, ResultStage.DIM_REDUCTION)
        )
        reports_root = (
            Path(config["reports_root"]).expanduser()
            if config.get("reports_root")
            else Path(default_reports_root(bids_root)).expanduser()
        )
        if config.get("dataset_name"):
            cohorts = [str(config["dataset_name"])]
        else:
            cohorts = sorted(
                path.name
                for path in dim_root.iterdir()
                if path.is_dir() and any(path.glob("foundation_*/runs/leaderboard.json"))
            )
        if not cohorts:
            logger.warning("No cohorts with foundation runs found under %s.", dim_root)
            return

        for cohort in cohorts:
            compare_cohort(
                dim_root,
                cohort,
                reports_root,
                bids_root=bids_root,
                embedding_model_key=config.get("embedding_model_key"),
                alignment_diagnostics_cohort_name=config.get(
                    "alignment_diagnostics_cohort_name",
                    config.get("dataset_name"),
                ),
                alignment_diagnostics_population=config.get("alignment_diagnostics_population"),
                variance_diagnostics_root=config.get("variance_diagnostics_root"),
                desc=config.get("desc", "base"),
            )
        return

    args = _run_args_from_config(config)
    validate_inputs(args)
    resolved_n_jobs = resolve_n_jobs(args.n_jobs)

    meta_df = (
        read_participants(Path(config["metadata"]).expanduser()) if config.get("metadata") else None
    )

    eval_specs = parse_eval_specs(
        require_config(config, "evals", expected_type=list),
        args.subject_col,
    )

    valid_selection_metrics = {*FIT_METRIC_COLUMNS, *DIM_REDUCTION_EVAL_METRIC_COLUMNS}
    eval_names = {spec["name"] for spec in eval_specs}

    if args.selection_metric not in valid_selection_metrics:
        raise ValueError(
            f"Unknown selection_metric '{args.selection_metric}'. "
            f"Valid metrics: {sorted(valid_selection_metrics)}"
        )
    if args.selection_eval_name and args.selection_eval_name not in eval_names:
        raise ValueError(
            f"Unknown selection_eval_name '{args.selection_eval_name}'. "
            f"Valid eval names: {sorted(eval_names)}"
        )

    reports_root = Path(args.reports_root) if args.reports_root else default_reports_root(bids_root)

    mode_specs, mode_tasks = build_and_validate_mode_specs(args)
    logger.info(
        "Dimensionality-reduction plan: %d task(s) -> %s",
        len(mode_tasks),
        ", ".join(f"{mode}/{representation}" for mode, representation in mode_tasks),
    )
    logger.info("Using %d outer worker(s) for fits/evals.", resolved_n_jobs)

    base_cache: dict[tuple[str, str, str], Any] = {}
    summaries: list[dict[str, Any]] = []
    task_failures: list[dict[str, str]] = []
    for mode, representation in mode_tasks:
        base_load_mode = "sensor" if args.input_mode == "raw" else "flat"
        try:
            summary = execute_analysis_mode(
                args=args,
                mode=mode,
                representation=representation,
                reducer_dims=mode_specs[mode],
                meta_df=meta_df,
                eval_specs=eval_specs,
                resolved_n_jobs=resolved_n_jobs,
                bids_root=bids_root,
                base_cache=base_cache,
                base_load_mode=base_load_mode,
                reports_root=reports_root,
            )
            summaries.append(summary)
        except Exception as exc:  # one mode failing must not abort the whole sweep
            logger.exception("Analysis mode '%s' (%s) failed.", mode, representation)
            task_failures.append(
                {"analysis_mode": mode, "representation": representation, "error": str(exc)}
            )
        finally:
            gc.collect()

    if not summaries:
        raise RuntimeError("All dimensionality-reduction tasks failed; see the errors above.")

    if len(mode_tasks) > 1 and not args.scope:
        rollup_report = generate_rollup_report(
            args=args,
            summaries=summaries,
            task_failures=task_failures,
        )
        summary_dir = summary_report_dir(reports_root, ReportStage.DIM_REDUCTION, create=True)
        summary_dir = summary_dir / slug(args.run_label or args.dataset_name)
        summary_dir.mkdir(parents=True, exist_ok=True)
        prefix = (
            f"foundation_{slug(str(args.embedding_model_key))}_"
            if args.input_mode == "foundation_embeddings"
            else ""
        )
        rollup_filename = f"{prefix}{slug(args.representation)}_rollup_leaderboard.html"
        rollup_path = summary_dir / rollup_filename
        rollup_report.save(rollup_path)
        logger.info("Roll-up leaderboard saved to: %s", rollup_path)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run checkpointed EEG dimensionality reduction.")
    parser.add_argument(
        "--cohort_config",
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
        help="Analysis/method config: analysis_modes (reducers + sweep per mode) "
        "(configs/analyses/dim_reduction/).",
    )
    parser.add_argument(
        "--alignment_transform",
        default=None,
        help="Reduce one materialized alignment variant (none or leace).",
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
        "--representation",
        choices=["epoch", "recording", "subject"],
        default=None,
        help="Representation granularity to reduce (e.g., epoch, subject, recording).",
    )
    parser.add_argument(
        "--reports_root",
        default=None,
        help="Custom root directory for reports (defaults to sibling of bids_root).",
    )
    parser.add_argument(
        "--derivative_root",
        default=None,
        help=(
            "Custom dimensionality-reduction output root. Normal runs write "
            "checkpointed outputs here; --compare_only reads results from here."
        ),
    )
    parser.add_argument(
        "--dataset_name",
        default=None,
        help="Compare one dataset with --compare_only; otherwise discover every dataset.",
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
        help="Regenerate reports from existing fit/eval inventories without refitting.",
    )
    parser.add_argument(
        "--scope",
        default=None,
        help="Run one scope only: a condition (e.g. EO_baseline) or pooled_all; the fits "
        "of each scope go to their own inventory, merged by a later --reports-only run.",
    )
    parser.add_argument(
        "--compare_only",
        action="store_true",
        help="Skip reduction and generate cross-model foundation comparison reports.",
    )
    parser.add_argument(
        "--descriptor_table_path",
        default=None,
        help="Override descriptor table path.",
    )
    parser.add_argument(
        "--embedding_derivative_root",
        default=None,
        help="Override foundation embedding root.",
    )
    parser.add_argument(
        "--embedding_model_key",
        default=None,
        help="Override foundation embedding model.",
    )
    args = parser.parse_args()

    if args.compare_only:
        if not args.bids_root:
            parser.error("--compare_only requires --bids_root.")
        run(
            {
                "compare_only": True,
                "bids_root": args.bids_root,
                "derivative_root": args.derivative_root,
                "reports_root": args.reports_root,
                "dataset_name": args.dataset_name,
            }
        )
        return

    if not args.cohort_config or not args.analysis_config:
        parser.error("normal runs require --cohort_config and --analysis_config.")

    config = resolve_cli_config(
        cohort_config=args.cohort_config,
        analysis_config=args.analysis_config,
        matched=args.matched,
        bids_root=args.bids_root,
        desc=args.desc,
        metadata=args.metadata,
        n_jobs=args.n_jobs,
        reports_root=args.reports_root,
        derivative_root=args.derivative_root,
        overwrite=args.overwrite,
        reports_only=args.reports_only,
        representation=args.representation,
        scope=args.scope,
        compare_only=args.compare_only,
        descriptor_table_path=args.descriptor_table_path,
        embedding_derivative_root=args.embedding_derivative_root,
        embedding_model_key=args.embedding_model_key,
    )
    if args.alignment_transform:
        transform = str(args.alignment_transform)
        base_model_key = str(config["embedding_model_key"])
        config["embedding_model_key"] = (
            base_model_key if transform == "none" else f"{base_model_key}_align-{transform}"
        )
    run(config)


if __name__ == "__main__":
    main()
