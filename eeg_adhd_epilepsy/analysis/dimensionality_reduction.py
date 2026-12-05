#!/usr/bin/env python3
"""Checkpointed 2D/3D dimensionality reduction and visualization for EEG data."""

from __future__ import annotations

import argparse
import gc
import logging
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.dim_reduction import (
    FIT_RUN_KEY_FIELDS,
    POOLED_CONDITION,
    build_availability_record,
    build_fit_request,
    parse_eval_specs,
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

from eeg_adhd_epilepsy.analysis.dataset import build_dataset, cap_windows_per_child, match_groups
from eeg_adhd_epilepsy.analysis.utils.common import (
    apply_family_qc_mask,
    families_for_analysis_unit,
    pool_containers,
    require_config,
)
from eeg_adhd_epilepsy.analysis.utils.dim_reduction import (
    build_and_validate_mode_specs,
    build_input_signature,
    build_output_root,
    build_run_config_payload,
    group_fit_requests,
    leading_components,
    scale_features,
    validate_inputs,
)
from eeg_adhd_epilepsy.io.bids import read_participants
from eeg_adhd_epilepsy.io.report_paths import (
    ReportStage,
    default_reports_root,
    summary_report_dir,
)
from eeg_adhd_epilepsy.reports.dim_reduction import generate_dataset_report
from eeg_adhd_epilepsy.utils.artifacts import freeze_config_used
from eeg_adhd_epilepsy.utils.config import resolve_cli_config
from eeg_adhd_epilepsy.utils.constants import DEFAULT_ANALYSIS_CONDITIONS

logger = logging.getLogger(__name__)
DEFAULT_CONDITIONS = list(DEFAULT_ANALYSIS_CONDITIONS)
RUN_INVENTORY_FLUSH_SIZE = 100
DEFAULT_REDUCER_PARAMS = {"UMAP": {"n_jobs": 1, "random_state": 42}, "PCA": {"random_state": 42}}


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
    """Enumerate analysis units and build 2D/3D fit requests for one scope/condition."""
    requests: list[dict[str, Any]] = []
    if args.input_mode == "raw" and args.analysis_mode == "flat":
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
        unit_container = cap_windows_per_child(
            unit_container, getattr(args, "max_windows_per_child", None), args.subject_col
        )
        if unit_container.dims != ("obs", "feature"):
            raise ValueError(
                "Dimensionality-reduction units must use the "
                f"('obs', 'feature') layout; got {unit_container.dims}."
            )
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
        # A reducer's `pca_components` fits it on that many leading principal components.
        reduced: dict[int, tuple[DataContainer, Any]] = {}

        for reducer_name, n_components in (
            (reducer, n) for reducer, dims in reducer_dims.items() for n in dims
        ):
            if n_components not in valid_components:
                continue
            params = dict(getattr(args, "reducer_params", {}).get(reducer_name, {}))
            n_pcs = params.pop("pca_components", None)
            container, signature = unit_container, container_signature
            if n_pcs is not None:
                if n_pcs not in reduced:
                    pcs = leading_components(unit_container, n_pcs)
                    reduced[n_pcs] = (pcs, fingerprint_container(pcs))
                container, signature = reduced[n_pcs]
            requests.append(
                build_fit_request(
                    container=container,
                    scope=scope,
                    condition=condition,
                    unit_spec=unit_spec,
                    reducer=reducer_name,
                    n_components=int(n_components),
                    input_signature=input_signature,
                    output_root=output_root,
                    overwrite=bool(args.overwrite),
                    subject_col=args.subject_col,
                    container_signature=signature,
                    reducer_params=params,
                    compute_fit_metrics=False,
                )
            )
    return requests


def _children_in_all(containers: list[DataContainer], subject_col: str) -> list[DataContainer]:
    """Each container restricted to the children present in all of them."""
    children = [set(np.asarray(c.coords[subject_col]).astype(str)) for c in containers]
    common = set.intersection(*children)
    return [
        c.isel(
            obs=np.flatnonzero(np.isin(np.asarray(c.coords[subject_col]).astype(str), list(common)))
        )
        for c in containers
    ]


def _get_base_container(
    base_cache: dict[tuple[str, str, str], Any],
    args: Any,
    *,
    condition: str,
    meta_df: Any,
    load_mode: str,
    representation: str,
) -> DataContainer:
    """Load (and cache) one condition's base container in a shared layout."""
    key = (condition, representation, load_mode, bool(getattr(args, "matched", False)))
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


def _iter_shared_memory_batch(tasks: list[Any], worker_fn: Any, max_workers: int) -> Any:
    """Yield fit results as workers finish without duplicating large arrays."""
    if not tasks:
        return
    if max_workers == 1 or len(tasks) <= 1:
        for task in tasks:
            yield worker_fn(task)
        return
    # Prime threadpoolctl's lazy imports on the main thread before spawning workers.
    threadpool_info()
    with parallel_backend("threading"):
        yield from Parallel(
            n_jobs=min(max_workers, len(tasks)),
            return_as="generator_unordered",
        )(delayed(worker_fn)(task) for task in tasks)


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
    """Run one analysis mode end-to-end (2D/3D fits and visualization report)."""
    args.analysis_mode = mode
    args.representation = representation
    reducers = list(reducer_dims)

    run_config = build_run_config_payload(args, reducers)
    args.run_config_hash = stable_hash(run_config, length=12)

    output_root = build_output_root(bids_root, args, mode, representation)
    run_variant = args.run_variant
    output_dataset_name = slug(args.run_label)
    output_root.mkdir(parents=True, exist_ok=True)
    if args.scope and not args.reports_only:
        # A scope job reopens the run: the reports job writes the run's status again.
        for marker in ("_RUN_SUCCESS", "_RUN_PARTIAL", "_RUN_FAILED"):
            (output_root / marker).unlink(missing_ok=True)
    runs_dir = output_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    config_snapshot = {
        key: value for key, value in vars(args).items() if key not in ("config", "scope")
    }
    freeze_config_used(config_snapshot, output_root, overwrite=True)

    # A --scope job keeps its own fit inventory; the reports job merges them.
    suffix = f"_{slug(args.scope)}" if args.scope else ""
    fit_runs_path = runs_dir / f"fit_runs{suffix}.json"
    run_summary_path = runs_dir / "run_summary.json"
    if args.reports_only:
        parts = sorted(runs_dir.glob("fit_runs_*.json"))
        if parts:
            write_json(
                runs_dir / "fit_runs.json",
                [record for part in parts for record in read_json(part)],
                indent=2,
            )
    elif args.overwrite or not fit_runs_path.exists():
        write_json(fit_runs_path, [], indent=2)

    base_containers_by_scope: dict[tuple[str, str], DataContainer] = {}
    unit_containers_by_key: dict[tuple[str, str, str], DataContainer] = {}
    data_availability: list[dict[str, Any]] = []
    dataset_stats: list[dict[str, Any]] = []
    report_path: Path | None = None
    fatal_error: str | None = None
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
            if args.matched and args.scope == POOLED_CONDITION:
                break  # the matched pooled set is drawn from the unmatched conditions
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
            if args.matched:
                # Each condition is matched on its own draw, so the children in both draws
                # are not matched: match the pooled set itself, a child's EO and EC together.
                unmatched = copy(args)
                unmatched.matched = False
                sources = [
                    _get_base_container(
                        base_cache,
                        unmatched,
                        condition=cond,
                        meta_df=meta_df,
                        load_mode=base_load_mode,
                        representation=representation,
                    )
                    for cond in args.conditions
                ]
                pooled_container = match_groups(
                    pool_containers(_children_in_all(sources, args.subject_col)),
                    args.group_filters,
                    getattr(args, "match_covariates", None),
                    pooled=True,
                )
            else:
                pooled_container = pool_containers(
                    [base_containers_by_scope[("condition", cond)] for cond in args.conditions]
                )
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
            requested = {request["fit_payload"]["fit_id"] for request in fit_requests}
            kept = [r for r in read_json(fit_runs_path) if r.get("fit_id") in requested]
            write_json(fit_runs_path, kept, indent=2)

            fit_runs = []
            fit_buffer: list[dict[str, Any]] = []
            completed_fits = 0
            try:
                for group_fits in _iter_shared_memory_batch(
                    fit_groups,
                    lambda group: run_fit_group(group, errors="raise"),
                    resolved_n_jobs,
                ):
                    for record in group_fits:
                        completed_fits += 1
                        logger.info(
                            "Completed fit %d/%d: %s [%s]",
                            completed_fits,
                            len(fit_requests),
                            _fit_progress_label(record),
                            record.get("status", "unknown"),
                        )
                    fit_runs.extend(group_fits)
                    fit_buffer.extend(group_fits)
                    if len(fit_buffer) >= RUN_INVENTORY_FLUSH_SIZE:
                        _update_runs_bulk(fit_runs_path, fit_buffer, key_fields=FIT_RUN_KEY_FIELDS)
                        fit_buffer.clear()
            finally:
                _update_runs_bulk(fit_runs_path, fit_buffer, key_fields=FIT_RUN_KEY_FIELDS)

        if not fit_runs:
            raise RuntimeError(
                f"No fit runs found in {fit_runs_path}. "
                "Dim reduction produced no successful fit inventory."
            )
        if args.scope:
            return {"analysis_mode": mode, "representation": representation, "scope": args.scope}

        for (scope, condition), container in base_containers_by_scope.items():
            stat = {
                "scope": scope,
                "condition": condition,
                "loaded_observations": int(container.meta.get("loaded_obs", container.X.shape[0])),
                "samples_used": int(container.X.shape[0]),
            }
            if hasattr(args, "subject_col") and args.subject_col in container.coords:
                stat["unique_subjects"] = int(
                    pd.Index(np.asarray(container.coords[args.subject_col]).astype(str)).nunique()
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
    except Exception as exc:
        fatal_error = str(exc)
        if args.scope and not args.reports_only:
            # The reports job merges this inventory: a failed scope keeps the run partial
            # (not archived) until the scope reruns, which drops this record.
            records = read_json(fit_runs_path) if fit_runs_path.exists() else []
            failure = {
                "status": "failed",
                "scope": args.scope,
                "analysis_mode": mode,
                "representation": representation,
                "reason": fatal_error,
            }
            write_json(fit_runs_path, [*records, failure], indent=2)
        raise
    finally:
        if not args.scope:
            run_summary_path.parent.mkdir(parents=True, exist_ok=True)
            write_run_status(
                output_root,
                fit_runs_path,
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
    }


def _run_args_from_config(config: dict[str, Any]) -> SimpleNamespace:
    """Build the per-run args namespace from the merged cohort+analysis config."""
    return SimpleNamespace(
        dataset_name=config.get("dataset_name"),
        run_label=config.get("run_label"),
        conditions=list(config.get("conditions", DEFAULT_CONDITIONS)),
        subjects=config.get("subjects"),
        subject_col=config.get("subject_col", "subject"),
        run_pooled=bool(config.get("run_pooled", False)),
        input_mode=config.get("input_mode", "raw"),
        analysis_mode=config.get("analysis_mode", "flat"),
        representation=config.get("representation", ""),
        bids_root=config.get("bids_root"),
        metadata=config.get("metadata"),
        use_derivatives=bool(config.get("use_derivatives", True)),
        task=config.get("task", "clinical"),
        segment_duration=float(config.get("segment_duration", 60.0)),
        max_windows_per_child=config.get("max_windows_per_child"),
        overlap=float(config.get("overlap", 0.0)),
        desc=config.get("desc", "base"),
        units=config.get("units"),
        descriptor_table_path=config.get("descriptor_table_path"),
        descriptor_families=config.get("descriptor_families"),
        descriptor_max_abs_value=config.get("descriptor_max_abs_value"),
        location_statistic=config.get("location_statistic"),
        embedding_derivative_root=config.get("embedding_derivative_root"),
        derivative_root=config.get("derivative_root"),
        embedding_model_key=config.get("embedding_model_key"),
        filter_col=list(config.get("filter_col", []) or []),
        filter_val=list(config.get("filter_val", []) or []),
        group_filters=config.get("group_filters"),
        matched=bool(config.get("matched", False)),
        match_covariates=config.get("match_covariates"),
        analysis_modes=config.get("analysis_modes"),
        scope=config.get("scope"),
        n_jobs=config.get("n_jobs", 1),
        reducer_params={
            name: {**DEFAULT_REDUCER_PARAMS.get(name, {}), **dict(params)}
            for name, params in {
                **DEFAULT_REDUCER_PARAMS,
                **{str(k): v for k, v in (config.get("reducer_params", {}) or {}).items()},
            }.items()
        },
        overwrite=bool(config.get("overwrite", False)),
        reports_only=bool(config.get("reports_only", False)),
        reports_root=config.get("reports_root"),
        qc=config.get("qc", {}),
        scaling=config.get("scaling"),
        interactive=bool(config.get("interactive", False)),
        color_by="subject",
    )


def run(config: dict[str, Any]) -> None:
    """Run the 2D/3D dimensionality-reduction sweep from a merged config dict."""
    bids_root = Path(config["bids_root"]).expanduser()
    args = _run_args_from_config(config)
    validate_inputs(args)
    resolved_n_jobs = resolve_n_jobs(args.n_jobs)

    meta_df = (
        read_participants(Path(config["metadata"]).expanduser()) if config.get("metadata") else None
    )
    # Cohort eval specs are used only to summarize cohort groups in the report overview.
    eval_specs = parse_eval_specs(
        require_config(config, "evals", expected_type=list),
        args.subject_col,
    )
    reports_root = Path(args.reports_root) if args.reports_root else default_reports_root(bids_root)

    mode_specs, mode_tasks = build_and_validate_mode_specs(args)
    logger.info(
        "Dimensionality-reduction plan: %d task(s) -> %s",
        len(mode_tasks),
        ", ".join(f"{mode}/{representation}" for mode, representation in mode_tasks),
    )
    logger.info("Using %d outer worker(s) for fits.", resolved_n_jobs)

    base_cache: dict[tuple[str, str, str], Any] = {}
    summaries: list[dict[str, Any]] = []
    for mode, representation in mode_tasks:
        base_load_mode = "sensor" if args.input_mode == "raw" else "flat"
        try:
            summaries.append(
                execute_analysis_mode(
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
            )
        except Exception:
            logger.exception("Analysis mode '%s' (%s) failed.", mode, representation)
        finally:
            gc.collect()

    if len(summaries) < len(mode_tasks):
        failed = len(mode_tasks) - len(summaries)
        raise RuntimeError(
            f"{failed} of {len(mode_tasks)} dimensionality-reduction tasks failed; see above."
        )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run 2D/3D EEG dimensionality reduction.")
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
        help="Analysis/method config: analysis_modes (reducers + 2D/3D dims) "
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
        help="Epoch variant of the preproc derivative: base or baserejected.",
    )
    parser.add_argument("--metadata", default=None, help="Override the participants.tsv path.")
    parser.add_argument("--n_jobs", type=int, default=None, help="Override worker count.")
    parser.add_argument(
        "--representation",
        choices=["epoch", "recording"],
        default=None,
        help="Representation granularity to reduce (epoch or recording).",
    )
    parser.add_argument(
        "--reports_root",
        default=None,
        help="Custom root directory for reports (defaults to sibling of bids_root).",
    )
    parser.add_argument(
        "--derivative_root",
        default=None,
        help="Custom dimensionality-reduction output root.",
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
        help="Regenerate 2D/3D reports from existing fit inventories without refitting.",
    )
    parser.add_argument(
        "--scope",
        default=None,
        help="Run one scope only: a condition (e.g. EO_baseline) or pooled_all; the fits "
        "of each scope go to their own inventory, merged by a later --reports-only run.",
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
