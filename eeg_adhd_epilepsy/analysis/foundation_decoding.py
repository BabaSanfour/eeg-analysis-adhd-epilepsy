#!/usr/bin/env python3
"""Direct EEG foundation-model probing, full fine-tuning, and LoRA."""

from __future__ import annotations

import argparse
import gc
import logging
from collections.abc import Iterator
from copy import copy
from pathlib import Path
from typing import Any

import coco_pipe.report
import numpy as np
import pandas as pd
from coco_pipe.decoding import (
    CVConfig,
    DecodingUnit,
    ExperimentConfig,
    execute_decoding_sweep_streaming,
    get_foundation_model_spec,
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
)
from eeg_adhd_epilepsy.analysis.universal_brain_backend import (
    is_universal_brain_model,
    register_universal_brain,
    validate_ubm_container,
)
from eeg_adhd_epilepsy.analysis.utils.common import (
    pool_containers_streaming,
    require_config,
)
from eeg_adhd_epilepsy.analysis.utils.decoding import (
    build_loader_args,
    foundation_provenance,
    prepare_decoding_scope,
    resolve_decoding_paths,
    scientific_config,
)
from eeg_adhd_epilepsy.reports.decoding import (
    generate_foundation_decoding_comparison,
    generate_foundation_decoding_report,
    generate_head_to_head_report,
)
from eeg_adhd_epilepsy.utils.artifacts import CSV_TEXT_DTYPES
from eeg_adhd_epilepsy.utils.config import resolve_cli_config

LOGGER = logging.getLogger(__name__)
register_universal_brain()


# ---------------------------------------------------------------------------
# Foundation unit construction
# ---------------------------------------------------------------------------


def _build_foundation_unit(
    condition: str,
    target_name: str,
    model_key: str,
    train_mode: str,
    model_cfg: dict[str, Any],
    sfreq: float,
    channels: list[str],
    target_container: Any,
    y: pd.Series,
    groups: np.ndarray,
    sample_metadata: pd.DataFrame,
    n_splits: int,
    provenance: dict[str, Any],
    capability: Any,
    config: dict[str, Any],
    derivative_root: Path,
    seed: int | None = None,
    is_primary: bool = True,
    cv_group_key: str = "group_id",
) -> Any:
    """One fit. ``seed`` (from the config's ``seeds``) sets the network's initial random
    weights via ``backend_kwargs`` and names the output; outer CV folds and the validation
    split keep ``random_state``."""
    from coco_pipe.decoding import (
        CheckpointConfig,
        DeviceConfig,
        LoRAConfig,
        NeuralFineTuneConfig,
        TrainerConfig,
        TuningConfig,
    )

    segment_duration = float(model_cfg["segment_duration"])
    # One fit gives both levels: every metric is scored per epoch and, as
    # "<metric>_by_recording", on the mean probability of a recording's test
    # epochs.

    # capability record is always top-level in every returned record
    capability_record = {
        "condition": condition,
        "target": target_name,
        **provenance,
        **capability.to_dict(),
    }
    context = {
        "condition": condition,
        "target": target_name,
        "model_key": model_key,
        "train_mode": train_mode,
        "seed": seed,
        "primary": is_primary,
        "segment_duration": segment_duration,
        "window_mismatch_policy": str(model_cfg["window_mismatch_policy"]),
        "cv_strategy": "stratified_group_kfold",
        "effective_n_splits": n_splits,
        "cv_random_state": int(config["random_state"]),
        "n_samples": int(len(y)),
        "n_groups": int(np.unique(groups).size),
        "capability": capability_record,
    }
    stem = (
        f"fit_{slug(condition)}_{slug(target_name)}_foundation_{slug(model_key)}_{slug(train_mode)}"
    )
    if seed is not None:
        stem += f"_seed{seed}"
    output_dir = derivative_root / "artifacts" / "fits" / stem

    if capability.status != "available":
        if config["on_unsupported"] == "error":
            raise RuntimeError(capability.reason)
        return {
            **context,
            "status": "skipped",
            "reason": capability.reason,
            "output_dir": str(output_dir),
        }

    backend_kwargs = dict(model_cfg["backend_kwargs"])
    if is_universal_brain_model(str(model_cfg["model_key"])):
        validate_ubm_container(target_container, expected_channels=channels)
    if seed is not None:
        backend_kwargs["seed"] = int(seed)

    mode_defaults = config["training_defaults"][train_mode]
    trainer = {
        **mode_defaults,
        **model_cfg["trainer"][train_mode],
    }
    neural = NeuralFineTuneConfig(
        model_key=str(model_cfg["model_key"]),
        backend=model_cfg["backend"],
        train_mode=train_mode,
        trainer=TrainerConfig(**trainer),
        device=DeviceConfig(device=model_cfg.get("device", config["device"])),
        checkpoints=(
            CheckpointConfig(output_dir=output_dir / "checkpoints")
            if config.get("save_checkpoints", True)
            else CheckpointConfig(output_dir=None)
        ),
        lora=(LoRAConfig(**model_cfg["lora"]) if train_mode == "lora" else None),
        sfreq=sfreq,
        ch_names=channels,
        backend_kwargs=backend_kwargs,
        class_weight=config["class_weight"],
    )
    # `grid` (per model and mode, e.g. {full: {trainer__lr: [...]}}) is searched on inner
    # folds grouped like the outer ones, scored with `tuning.scoring`.
    grid = (model_cfg.get("grid") or {}).get(train_mode)
    tuning_cfg = config.get("tuning") or {}
    tuning = TuningConfig(enabled=False)
    if grid:
        tuning = TuningConfig(
            enabled=True,
            scoring=tuning_cfg.get("scoring", "balanced_accuracy"),
            cv=CVConfig(
                strategy="stratified_group_kfold",
                n_splits=min(int(tuning_cfg.get("n_splits", 3)), n_splits),
                shuffle=True,
                random_state=int(config["random_state"]),
                group_key=cv_group_key,
            ),
        )
    model_name = f"{model_key}_{train_mode}"
    experiment_config = ExperimentConfig(
        task="classification",
        tag=f"{target_name}_{model_key}_{train_mode}",
        random_state=int(config["random_state"]),
        models={model_name: neural},
        grids={model_name: grid} if grid else None,
        tuning=tuning,
        cv=CVConfig(
            strategy="stratified_group_kfold",
            n_splits=n_splits,
            shuffle=True,
            random_state=int(config["random_state"]),
            group_key=cv_group_key,
            score_by="recording",
        ),
        statistical_assessment=grouped_chance_assessment(
            config["chance_method"],
            n_permutations=int(config["n_permutations"]),
            store_null=bool(config["store_null_distribution"]),
            unit_column="inference_unit",
            # the accuracy of always predicting the larger group
            p0="majority" if config["chance_method"] == "binomial" else "auto",
        ),
        metrics=config["metrics"],
        use_scaler=False,
        sample_weight=config.get("sample_weight"),
        n_jobs=1,
        verbose=bool(config["verbose"]),
    )

    return DecodingUnit(
        experiment_config=experiment_config,
        X=np.asarray(target_container.X, dtype=np.float32),
        y=y,
        output_dir=output_dir,
        context=context,
        run_config={**scientific_config(config), **context},
        groups=groups,
        feature_names=channels,
        sample_ids=sample_metadata["sample_id"].astype(str),
        sample_metadata=sample_metadata,
        inferential_unit=("Group_id" if cv_group_key == MATCH_PAIR_COL else "group"),
        overwrite=bool(config["overwrite"]),
        include_p_values=True,
    )


def _enumerate_foundation_scope(
    condition: str,
    model_cfg: dict[str, Any],
    container: Any,
    spec: Any,
    provenance: dict[str, Any],
    evals: list[dict[str, Any]],
    train_modes: list[str],
    config: dict[str, Any],
    derivative_root: Path,
) -> Iterator[Any]:
    from coco_pipe.decoding.foundation_models import (
        check_capability,
        normalize_inclusive_endpoint,
    )

    model_key = str(model_cfg["model_key"])
    # A model entry may run under its own name (e.g. a random-init copy) and modes.
    name = str(model_cfg.get("name", model_key))
    train_modes = model_cfg.get("train_modes", train_modes)
    segment_duration = float(model_cfg["segment_duration"])
    # The rate of the data: the estimator resamples it to the model's.
    sfreq = float(container.meta["sfreq"])

    container, window_reason = normalize_inclusive_endpoint(
        container,
        segment_duration=segment_duration,
        expected_sfreq=sfreq,
        model_key=model_key,
        on_mismatch=model_cfg["window_mismatch_policy"],
    )
    if container is None:
        for train_mode in train_modes:
            yield {
                **provenance,
                "condition": condition,
                "target": "N/A",
                "train_mode": train_mode,
                "status": "skipped",
                "reason": f"Window length mismatch for {model_key}: {window_reason}",
                "primary": train_mode == "full" or "full" not in train_modes,
            }
        return

    channels = [str(value) for value in container.coords["channel"]]
    if is_universal_brain_model(model_key):
        validate_ubm_container(container, expected_channels=channels)
    for eval_spec in evals:
        target_name = eval_spec.get("name", eval_spec["target_col"])
        if target_name == "condition_separation" and condition != "pooled":
            continue
        try:
            target_container, y, groups, sample_metadata, n_splits = prepare_decoding_scope(
                container,
                eval_spec,
                scope=condition,
                group_col=eval_spec["group_col"],
                session_col=config["session_col"],
                subject_col=config["subject_col"],
                requested_splits=int(config["cv"]["n_splits"]),
            )
            if target_container is not None and MATCH_PAIR_COL in target_container.coords:
                cv_group_key = MATCH_PAIR_COL
                cv_groups = np.asarray(target_container.coords[MATCH_PAIR_COL]).astype(str)
                sample_metadata = sample_metadata.assign(**{MATCH_PAIR_COL: cv_groups})
                n_splits = safe_group_n_splits(
                    y, cv_groups, requested=int(config["cv"]["n_splits"])
                )
            else:
                cv_group_key = "group_id"
                cv_groups = groups
        except Exception as exc:
            yield {
                "condition": condition,
                "target": target_name,
                "model_key": model_key,
                "status": "failed",
                "reason": f"{type(exc).__name__}: {exc}",
                **provenance,
            }
            continue

        for train_mode in train_modes:
            capability = check_capability(
                model_key,
                train_mode=train_mode,
                sfreq=sfreq,
                ch_names=channels,
                backend=model_cfg["backend"],
                backend_kwargs=model_cfg["backend_kwargs"],
            )
            is_primary = train_mode == "full" or "full" not in train_modes
            for seed in config.get("seeds") or [None]:
                yield _build_foundation_unit(
                    condition=condition,
                    target_name=target_name,
                    model_key=name,
                    train_mode=train_mode,
                    model_cfg=model_cfg,
                    sfreq=sfreq,
                    channels=channels,
                    target_container=target_container,
                    y=y,
                    groups=cv_groups,
                    sample_metadata=sample_metadata,
                    n_splits=n_splits,
                    provenance=provenance,
                    capability=capability,
                    config=config,
                    derivative_root=derivative_root,
                    seed=seed,
                    is_primary=is_primary,
                    cv_group_key=cv_group_key,
                )


def _foundation_scope_units(
    condition: str,
    model_cfg: dict[str, Any],
    container: Any,
    spec: Any,
    provenance: dict[str, Any],
    *,
    evals: list[dict[str, Any]],
    train_modes: list[str],
    config: dict[str, Any],
    derivative_root: Path,
    failures: list[dict[str, Any]],
) -> list[DecodingUnit]:
    """Build one scope's decoding units; append enumeration skips to *failures*."""
    units: list[DecodingUnit] = []
    for item in _enumerate_foundation_scope(
        condition=condition,
        model_cfg=model_cfg,
        container=container,
        spec=spec,
        provenance=provenance,
        evals=evals,
        train_modes=train_modes,
        config=config,
        derivative_root=derivative_root,
    ):
        if isinstance(item, DecodingUnit):
            units.append(item)
        else:
            failures.append(item)
    return units


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _foundation_primary_mask(frame: pd.DataFrame) -> pd.Series:
    """Successful primary foundation rows."""
    if not {"status", "primary"}.issubset(frame.columns):
        return pd.Series(False, index=frame.index)
    return (frame["status"] == "success") & frame["primary"].fillna(False).astype(bool)


def _load_capability_matrix(derivative_root: Path) -> list[dict[str, Any]]:
    """Read the persisted capability matrix (for reports/reuse), or []."""
    path = derivative_root / "capability_matrix.csv"
    if not path.exists():
        return []
    try:
        return pd.read_csv(path, dtype=CSV_TEXT_DTYPES).to_dict("records")
    except pd.errors.EmptyDataError:
        return []


def _selected_evals(config: dict[str, Any]) -> list[dict[str, Any]]:
    """The cohort's evals named in ``targets`` (e.g. ``--targets``), else every eval but
    those in ``exclude_targets`` (the positive controls: fine-tuning decodes the clinical
    question)."""
    evals = require_config(config, "evals", expected_type=list)
    targets = config.get("targets")
    if targets:
        missing = set(targets) - {spec.get("name") for spec in evals}
        if missing:
            raise ValueError(f"targets {sorted(missing)} are not evals of the cohort.")
        return [spec for spec in evals if spec.get("name") in targets]
    excluded = set(config.get("exclude_targets") or [])
    kept = [spec for spec in evals if spec.get("name") not in excluded]
    if not kept:
        raise ValueError("exclude_targets leaves no eval of the cohort: pass --targets.")
    return kept


def _iter_foundation_unit_batches(
    config: dict[str, Any],
    metadata,
    cfg_hash: str,
    derivative_root: Path,
    failures: list[dict[str, Any]],
) -> Iterator[list[DecodingUnit]]:
    """Yield one scope's decoding units at a time, streaming data per model.

    Loads each model's per-condition containers (and the optional pooled
    container) lazily, builds that scope's units, yields them, then releases the
    model's containers before advancing to the next model. This bounds host
    memory to a single model's scopes instead of materializing every
    ``model × condition`` container (plus pooled copies) at once, which is what
    was OOM-killing the run. Enumeration-time skips accumulate into *failures*.
    """
    conditions = require_config(config, "conditions", expected_type=list, cast_str=True)
    model_configs = require_config(config, "models", expected_type=list)
    train_modes = config["train_modes"]
    evals = _selected_evals(config)
    # pooled_only: only the EO+EC fit (the single-condition fits of the same config ran)
    pooled_only = bool(config.get("pooled_only", False))
    run_pooled = pooled_only or bool(config.get("run_pooled", False))

    for model_cfg in model_configs:
        model_key = str(model_cfg["model_key"])
        loader_args = build_loader_args(
            config,
            input_mode="raw",
            layout_mode="sensor",
            segment_duration=float(model_cfg["segment_duration"]),
            overlap=float(model_cfg["overlap"]),
            use_derivatives=bool(model_cfg["use_derivatives"]),
        )
        # The models take epochs, never a signal averaged over a recording.
        loader_args.representation = "epoch"
        spec = get_foundation_model_spec(model_key)
        provenance = foundation_provenance(model_cfg, spec, config_hash=cfg_hash)

        matched = bool(config.get("matched", False))
        match_pooled = matched and run_pooled and len(conditions) > 1
        effective_args = copy(loader_args)
        if match_pooled:
            effective_args.matched = False

        pool_outlines: list[DataContainer] = []
        pool_loaders: list[Any] = []
        for condition in conditions:
            loaded = build_dataset(effective_args, metadata, condition, target_col=None)
            if run_pooled and len(conditions) > 1:
                pool_outlines.append(container_outline(loaded))
                pool_loaders.append(
                    lambda args=effective_args, cond=condition: build_dataset(
                        args, metadata, cond, target_col=None
                    )
                )
            if not pooled_only:
                scope_container = (
                    match_groups(
                        loaded, effective_args.group_filters, effective_args.match_covariates
                    )
                    if match_pooled
                    else loaded
                )
                yield _foundation_scope_units(
                    condition,
                    model_cfg,
                    scope_container,
                    spec,
                    provenance,
                    evals=evals,
                    train_modes=train_modes,
                    config=config,
                    derivative_root=derivative_root,
                    failures=failures,
                )
                del scope_container
            del loaded
            gc.collect()
        if len(pool_outlines) > 1:
            pooled = (
                pool_matched_containers_streaming(
                    pool_outlines,
                    pool_loaders,
                    group_filters=effective_args.group_filters,
                    covariates=effective_args.match_covariates,
                    subject_col=str(config["subject_col"]),
                )
                if match_pooled
                else pool_containers_streaming(pool_outlines, pool_loaders)
            )
            yield _foundation_scope_units(
                "pooled",
                model_cfg,
                pooled,
                spec,
                provenance,
                evals=evals,
                train_modes=train_modes,
                config=config,
                derivative_root=derivative_root,
                failures=failures,
            )
            del pooled
        del pool_outlines, pool_loaders
        gc.collect()


def run(config: dict[str, Any]) -> Path:
    (
        bids_root,
        derivative_root,
        report_root,
        metadata,
        cfg_hash,
        reports_root,
        dataset_name_slug,
    ) = resolve_decoding_paths(config, input_mode="foundation")
    compare_only = bool(config.get("compare_only", False))
    reports_only = bool(config.get("reports_only", False))

    if not compare_only:
        if reports_only:
            records = load_sweep_records(derivative_root)
        else:
            # Enumeration skips + runtime failures land here; the streaming
            # executor extends it in place, so the closure below sees them all.
            failures: list[dict[str, Any]] = []

            def _write_capability_matrix(
                frame: pd.DataFrame, recs: list[dict[str, Any]], output_root: Path
            ) -> None:
                # capability is a top-level dict on every unit record and every
                # enumeration-time skip (set in _build_foundation_unit / scope).
                caps = [r["capability"] for r in recs if isinstance(r.get("capability"), dict)]
                caps += [f["capability"] for f in failures if isinstance(f.get("capability"), dict)]
                if caps:
                    pd.DataFrame(caps).to_csv(output_root / "capability_matrix.csv", index=False)

            records, _ = execute_decoding_sweep_streaming(
                _iter_foundation_unit_batches(
                    config, metadata, cfg_hash, derivative_root, failures
                ),
                failures,
                config=config,
                output_root=derivative_root,
                primary_mask=_foundation_primary_mask,
                reallocate_inner_jobs=False,
                extra_outputs=_write_capability_matrix,
                run_metadata={
                    "dataset_name": config["dataset_name"],
                    "input_mode": "foundation",
                    "config_hash": cfg_hash,
                    "run_variant": derivative_root.name,
                },
            )

        capability_records = _load_capability_matrix(derivative_root)
        sweep = read_sweep(derivative_root)
        if config.get("detailed_unit_reports", False):
            coco_pipe.report.render_unit_reports(
                sweep,
                report_root / "units",
                modes=config.get("detailed_unit_report_modes", ["flat"]),
                feature_metadata=None,
                asset_urls=config.get("report_asset_urls", "inline"),
                title_fn=lambda record: (
                    f"{record.get('target')}: {record.get('analysis_mode')}/"
                    f"{record.get('unit_name')} ({record.get('selection_mode')})"
                ),
            )
        generate_foundation_decoding_report(
            report_root / "dataset_summary.html",
            records,
            sweep=sweep,
            title=f"Foundation Decoding: {config['dataset_name']}",
            config=redact_sensitive(config),
            capability_records=capability_records,
            figures_dir=report_root / "figures",
        )

    if compare_only or config.get("write_shared_comparison_report", True):
        generate_foundation_decoding_comparison(
            bids_root=bids_root,
            reports_root=reports_root,
            dataset_name=dataset_name_slug,
            config=redact_sensitive(config),
            derivative_root=config.get("derivative_root"),
        )
        generate_head_to_head_report(
            bids_root=bids_root,
            reports_root=reports_root,
            dataset_name=dataset_name_slug,
            derivative_root=config.get("derivative_root"),
            asset_urls=config["report_asset_urls"],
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
            "Analysis/method config: models, train_modes "
            "(configs/analyses/decoding/foundation.yaml)."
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
    parser.add_argument("--reports_root", default=None, help="Override reports root (else config).")
    parser.add_argument(
        "--derivative_root",
        default=None,
        help="Custom decoding output root, independent of the input BIDS root.",
    )
    parser.add_argument(
        "--model_key",
        default=None,
        help="Run one model of the analysis config, by its name (else its model_key).",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Evals to decode, in place of the analysis config's targets (e.g. the clinical "
        "question of a cohort whose eval has another name).",
    )
    parser.add_argument(
        "--pooled_only",
        action="store_true",
        help="Fit EO and EC pooled only (the single-condition fits ran in a run of their own).",
    )
    parser.add_argument(
        "--ubm_epochs_root",
        default=None,
        help="Optional directory holding pre-adapted consolidated 8 s Universal Brain epochs.",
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
        reports_root=args.reports_root,
        derivative_root=args.derivative_root,
        overwrite=args.overwrite,
        reports_only=args.reports_only,
        compare_only=args.compare_only,
        write_shared_comparison_report=args.write_shared_comparison_report,
    )
    if args.pooled_only:
        config["pooled_only"] = True
    if args.ubm_epochs_root:
        config["ubm_epochs_root"] = args.ubm_epochs_root
    if args.targets:
        config["targets"] = list(args.targets)
    if args.model_key:
        config["models"] = [
            model
            for model in config["models"]
            if str(model.get("name", model["model_key"])) == args.model_key
        ]
        if not config["models"]:
            parser.error(f"model_key '{args.model_key}' is not declared in the analysis config.")
    run(config)


if __name__ == "__main__":
    main()
