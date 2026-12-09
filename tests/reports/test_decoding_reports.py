import json

import numpy as np
import pandas as pd
import pytest
from coco_pipe.decoding import (
    ClassicalModelConfig,
    CVConfig,
    DecodingUnit,
    ExperimentConfig,
    execute_decoding_sweep,
    read_sweep,
)
from coco_pipe.io.quality import QCResult, SubjectDropRecord
from coco_pipe.report import (
    best_rows,
    display_frame,
    primary_metric_column,
    signature_compatibility,
)
from coco_pipe.utils import slug

from eeg_adhd_epilepsy.io.bids import ResultStage, get_results_root
from eeg_adhd_epilepsy.reports._common import (
    AlignmentDiagnosticsSpec,
    load_alignment_diagnostics,
)
from eeg_adhd_epilepsy.reports.decoding import (
    _apply_legacy_head_to_head_migration_policy,
    generate_decoding_summary_report,
    generate_foundation_decoding_comparison,
    generate_foundation_decoding_report,
    generate_head_to_head_report,
)


def _asset_urls():
    return {"plotly": "about:blank", "tailwind": "about:blank", "pako": "about:blank"}


def test_legacy_head_to_head_migration_policy_is_explicit_and_non_mutating():
    original = pd.DataFrame(
        [
            {"model": "legacy"},
            {"model": "current", "transform": "leace", "reduction_mode": "pca"},
        ]
    )

    migrated = _apply_legacy_head_to_head_migration_policy(original)

    assert pd.isna(original.loc[0, "transform"])
    assert migrated["transform"].tolist() == ["none", "leace"]
    assert migrated["reduction_mode"].tolist() == ["all_dimensions", "pca"]


def test_alignment_diagnostics_section_matches_decoding_cohort_and_population(tmp_path):
    root = tmp_path / "variance_diagnostics" / "base" / slug("demo")
    root.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "transform": "none",
                "cohort_name": cohort,
                "population": population,
                "selection_fingerprint": f"{cohort}-{population}",
                "scope": "pooled",
                "eval_name": "diagnosis",
                "target_col": "diagnosis",
                "metric": "between_subject_excess_over_null",
                "value": 0.4,
            }
            for cohort, population in (
                ("wanted", "clinical_task_subset"),
                ("other", "clinical_task_subset"),
                ("wanted", "transform_training_population"),
            )
        ]
    ).to_csv(root / "variance_diagnostics.csv", index=False)

    diagnostics = load_alignment_diagnostics(
        AlignmentDiagnosticsSpec(
            base_model_key="demo",
            cohort_name="wanted",
            population="clinical_task_subset",
            root=tmp_path / "variance_diagnostics",
            desc="base",
        ),
    )

    assert set(diagnostics["cohort_name"]) == {"wanted"}
    assert set(diagnostics["population"]) == {"clinical_task_subset"}


def test_alignment_diagnostics_rejects_inferred_aligned_model_keys(tmp_path):
    with pytest.raises(ValueError, match="exact non-empty base model key"):
        load_alignment_diagnostics(
            AlignmentDiagnosticsSpec(
                base_model_key="demo_align-leace",
                cohort_name="cohort",
                population="clinical_task_subset",
                root=tmp_path / "variance_diagnostics",
                desc="base",
            ),
        )


def test_alignment_diagnostics_requires_explicit_schema(tmp_path):
    root = tmp_path / "variance_diagnostics" / "base" / slug("demo")
    root.mkdir(parents=True)
    pd.DataFrame([{"metric": "between_subject_excess_over_null", "value": 0.4}]).to_csv(
        root / "variance_diagnostics.csv", index=False
    )

    with pytest.raises(ValueError, match="missing required columns"):
        load_alignment_diagnostics(
            AlignmentDiagnosticsSpec(
                base_model_key="demo",
                cohort_name="cohort",
                population="clinical_task_subset",
                root=tmp_path / "variance_diagnostics",
                desc="base",
            ),
        )


def _run_sweep(
    root,
    unit_specs,
    *,
    failures=(),
    metrics=("accuracy", "balanced_accuracy"),
):
    rng = np.random.default_rng(7)
    groups = np.repeat([f"g{i}" for i in range(6)], 2)
    y = np.repeat([0, 0, 0, 1, 1, 1], 2)
    base_X = rng.normal(size=(len(y), 2))
    base_X[:, 0] += 1.5 * y
    meta = pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(len(y))],
            "group_id": groups,
            "Subject": groups,
            "Session": ["01"] * len(y),
        }
    )
    units = []
    for idx, spec in enumerate(unit_specs):
        stem = spec["stem"]
        model_name = spec.get("model", "logreg")
        cfg = ExperimentConfig(
            task="classification",
            tag=stem,
            random_state=42,
            models={
                model_name: ClassicalModelConfig(
                    estimator="LogisticRegression",
                    params={"max_iter": 200},
                )
            },
            cv=CVConfig(
                strategy="stratified_group_kfold",
                n_splits=2,
                shuffle=True,
                random_state=42,
                group_key="group_id",
            ),
            metrics=list(metrics),
            use_scaler=True,
            n_jobs=1,
            verbose=False,
        )
        units.append(
            DecodingUnit(
                experiment_config=cfg,
                X=base_X + 0.05 * idx,
                y=y,
                output_dir=root / "artifacts" / "fits" / stem,
                context=dict(spec["context"]),
                run_config={"stem": stem, **spec["context"]},
                groups=groups,
                feature_names=spec.get(
                    "feature_names", ["Fp1_mean_log_abs_alpha", "Fz_mean_entropy"]
                ),
                sample_ids=meta["sample_id"],
                sample_metadata=meta,
                include_p_values=False,
            )
        )
    records, _ = execute_decoding_sweep(
        units,
        list(failures),
        config={"n_jobs": 1},
        output_root=root,
    )
    return records, read_sweep(root)


def _foundation_unit_specs(model_keys=("labram", "cbramod")):
    specs = []
    for target in ("adhd", "medication"):
        for model_key in model_keys:
            for train_mode in ("full", "lora"):
                specs.append(
                    {
                        "stem": f"{target}_{model_key}_{train_mode}",
                        "model": f"{model_key}_{train_mode}",
                        "context": {
                            "condition": "EO",
                            "target": target,
                            "model_key": model_key,
                            "train_mode": train_mode,
                            "primary": train_mode == "full",
                        },
                    }
                )
    return specs


def test_decoding_report_metric_priority_prefers_balanced_accuracy():
    frame = pd.DataFrame(
        [
            {"accuracy_mean": 0.9, "balanced_accuracy_mean": 0.62},
            {"accuracy_mean": 0.8, "balanced_accuracy_mean": 0.71},
        ]
    )
    assert primary_metric_column(frame) == "balanced_accuracy_mean"


def test_decoding_report_best_rows_rank_by_primary_then_fdr():
    frame = pd.DataFrame(
        [
            {
                "scope": "EO",
                "target": "adhd",
                "model": "rf",
                "status": "success",
                "balanced_accuracy_mean": 0.7,
                "p_value_fdr": 0.04,
            },
            {
                "scope": "EO",
                "target": "adhd",
                "model": "logreg",
                "status": "success",
                "balanced_accuracy_mean": 0.7,
                "p_value_fdr": 0.02,
            },
        ]
    )
    best, metric = best_rows(
        frame,
        ("scope", "target"),
        tie_breakers=(("p_value_fdr", True), ("p_value", True)),
    )
    assert metric == "balanced_accuracy_mean"
    assert best.loc[0, "model"] == "logreg"


def test_decoding_report_cv_compatibility_detects_mismatches():
    design = {
        "cohort_signature": "same-samples",
        "cv_strategy": "stratified_group_kfold",
        "effective_n_splits": 5,
        "cv_random_state": 42,
    }
    frame = pd.DataFrame(
        [
            {"scope": "EO", "target": "adhd", "cv_signature": "cv-a", **design},
            {"scope": "EO", "target": "adhd", "cv_signature": "cv-b", **design},
            {"scope": "EC", "target": "adhd", "cv_signature": "cv-a", **design},
            {"scope": "EC", "target": "adhd", "cv_signature": "cv-a", **design},
        ]
    )
    compatibility = signature_compatibility(frame, ("scope", "target"))
    eo = compatibility[compatibility["scope"] == "EO"].iloc[0]
    ec = compatibility[compatibility["scope"] == "EC"].iloc[0]
    assert not bool(eo["paired_compatible"])
    assert eo["mismatched_fields"] == "cv_signature"
    assert bool(ec["paired_compatible"])

    # A group whose rows do not record the design is unverified, not compatible.
    unsigned = signature_compatibility(frame.drop(columns="cohort_signature"), ("scope",))
    assert not unsigned["paired_compatible"].any()


def test_foundation_visual_report_uses_coco_pipe_comparisons(tmp_path):
    figures_dir = tmp_path / "figures"
    records, sweep = _run_sweep(
        tmp_path / "sweep",
        _foundation_unit_specs(),
    )
    records = [
        *records,
        {
            "condition": "EO",
            "target": "adhd",
            "model_key": "eegpt",
            "train_mode": "lora",
            "status": "skipped",
            "reason": "unsupported",
        },
    ]
    output = generate_foundation_decoding_report(
        tmp_path / "visual.html",
        records,
        sweep=sweep,
        title="Foundation Figures",
        config={"report_asset_urls": _asset_urls()},
        capability_records=[
            {
                "condition": "EO",
                "target": "adhd",
                "model_key": "labram",
                "train_mode": "lora",
                "status": "available",
                "reason": "",
            }
        ],
        figures_dir=figures_dir,
    )
    html = output.read_text(encoding="utf-8")
    assert "Scientific Overview" in html
    assert "Full Fine-Tuning Leaderboard" in html
    assert "LoRA Leaderboard" in html
    assert "Linear Probe Leaderboard" not in html
    assert "Training-Mode Comparison" in html
    assert "Foundation Capability Matrix" in html
    assert "Per-Result Diagnostics" in html
    assert "Skipped and Failed Units" in html
    assert not list(figures_dir.glob("*.png"))


def test_foundation_visual_report_handles_empty_records(tmp_path):
    output = generate_foundation_decoding_report(
        tmp_path / "empty.html",
        [],
        title="Foundation Figures",
        config={"report_asset_urls": _asset_urls()},
    )
    assert "No foundation decoding units were produced." in output.read_text(encoding="utf-8")


def test_foundation_comparison_aggregates_models_modes_and_capabilities(tmp_path):
    bids_root = tmp_path / "BIDS"
    decoding_base = tmp_path / "scratch" / "derivatives" / "decoding"
    decoding_root = decoding_base / "dataset"
    for model_key in ("labram", "cbramod"):
        run_root = decoding_root / f"foundation_{model_key}"
        _run_sweep(
            run_root,
            _foundation_unit_specs(model_keys=(model_key,)),
        )
        pd.DataFrame(
            [
                {
                    "condition": "EO",
                    "target": "adhd",
                    "model_key": model_key,
                    "train_mode": "lora",
                    "status": "available",
                    "reason": "",
                }
            ]
        ).to_csv(run_root / "capability_matrix.csv", index=False)

    outputs = generate_foundation_decoding_comparison(
        bids_root=bids_root,
        reports_root=tmp_path / "reports",
        dataset_name="dataset",
        config={"report_asset_urls": _asset_urls()},
        derivative_root=decoding_base,
    )

    assert outputs is not None
    comparison_csv, report_path, capability_csv = outputs
    comparison = pd.read_csv(comparison_csv)
    assert set(comparison["model_key"]) == {"labram", "cbramod"}
    assert set(comparison["train_mode"]) == {"full", "lora"}
    assert set(comparison["run_variant"]) == {"foundation_labram", "foundation_cbramod"}
    assert capability_csv is not None
    capabilities = pd.read_csv(capability_csv)
    assert set(capabilities["model_key"]) == {"labram", "cbramod"}
    html = report_path.read_text(encoding="utf-8")
    assert "Full Fine-Tuning Leaderboard" in html
    assert "LoRA Leaderboard" in html
    assert "Linear Probe Leaderboard" not in html
    assert "Training-Mode Comparison" in html
    assert "Foundation Capability Matrix" in html


def test_csv_readers_preserve_hex_hashes_and_string_ids(tmp_path):
    from eeg_adhd_epilepsy.analysis.variance_diagnostics import write_variance_diagnostics
    from eeg_adhd_epilepsy.io.bids import read_participants
    from eeg_adhd_epilepsy.io.report_paths import ReportStage, summary_report_dir
    from eeg_adhd_epilepsy.qc.preproc_qc import load_stage_run_lookup

    # 1. Stage-18 capability_matrix.csv preserves scientific-notation and leading-zero hashes.
    decoding_base = tmp_path / "decoding"
    decoding_root = decoding_base / "dataset"
    for model_key, cfg_hash in (("luna", "1e6901662335"), ("cbramod", "000012345678")):
        run_root = decoding_root / f"foundation_cfg-{cfg_hash}"
        _run_sweep(run_root, _foundation_unit_specs(model_keys=(model_key,)))
        pd.DataFrame(
            [
                {
                    "condition": "EO",
                    "target": "adhd",
                    "config_hash": cfg_hash,
                    "model_key": model_key,
                    "train_mode": "full",
                    "status": "available",
                    "reason": "",
                }
            ]
        ).to_csv(run_root / "capability_matrix.csv", index=False)

    outputs = generate_foundation_decoding_comparison(
        bids_root=tmp_path / "BIDS",
        reports_root=tmp_path / "reports",
        dataset_name="dataset",
        config={"report_asset_urls": _asset_urls()},
        derivative_root=decoding_base,
    )
    assert outputs is not None
    _, _, capability_csv = outputs
    assert capability_csv is not None
    caps = pd.read_csv(capability_csv, dtype={"config_hash": str})
    assert set(caps["config_hash"]) == {"1e6901662335", "000012345678"}

    # 2. Variance diagnostics write/merge and alignment loader preserve hex selection_fingerprint.
    vd_dir = tmp_path / "variance_diagnostics" / "base" / slug("luna")
    base_row = {
        "cohort_name": "cohort",
        "population": "clinical_task_subset",
        "selection_fingerprint": "1e6901662335",
        "scope": "pooled",
        "eval_name": "diagnosis",
        "target_col": "diagnosis",
        "metric": "between_subject_excess_over_null",
        "value": 0.4,
    }
    write_variance_diagnostics([{**base_row, "transform": "none"}], vd_dir)
    write_variance_diagnostics([{**base_row, "transform": "leace", "value": 0.1}], vd_dir)
    diagnostics = load_alignment_diagnostics(
        AlignmentDiagnosticsSpec(
            base_model_key="luna",
            cohort_name="cohort",
            population="clinical_task_subset",
            root=tmp_path / "variance_diagnostics",
            desc="base",
        )
    )
    assert set(diagnostics["selection_fingerprint"]) == {"1e6901662335"}

    # 3. participants.tsv and QC summary CSVs keep string IDs / leading zeros intact.
    tsv_path = tmp_path / "participants.tsv"
    tsv_path.write_text(
        "participant_id\tpatient_group_id\tadhd\nsub-0001\t1e6901662335\t1\nsub-0002\t0007\t0\n",
        encoding="utf-8",
    )
    participants = read_participants(tsv_path)
    assert participants["subject"].tolist() == ["0001", "0002"]
    assert participants["patient_group_id"].tolist() == ["1e6901662335", "0007"]

    summary_dir = summary_report_dir(tmp_path / "reports", ReportStage.RAW_QC_PRE_BASE, create=True)
    pd.DataFrame(
        [
            {
                "subject_id": "0001",
                "session_id": "01",
                "run_id": "02",
                "subject_session_prefix": "sub-0001_ses-01",
                "run_prefix": "1e6901662335",
                "filepath": "/tmp/sub-0001_ses-01_run-02.vhdr",
            }
        ]
    ).to_csv(summary_dir / "raw_qc_runs.csv", index=False)
    lookup = load_stage_run_lookup(
        tmp_path / "reports", ReportStage.RAW_QC_PRE_BASE, csv_name="raw_qc_runs.csv"
    )
    assert lookup["1e6901662335"]["subject_id"] == "0001"
    assert lookup["1e6901662335"]["session_id"] == "01"
    assert lookup["1e6901662335"]["run_id"] == "02"


def test_decoding_summary_is_grouped_by_scope_and_analysis_plan(tmp_path):
    records = []
    modes = [
        "flat",
        "sensor",
        "subfamily",
        "sensor_within_subfamily",
        "descriptor",
        "descriptor_sensor",
    ]
    for scope in ("EO_baseline", "EC_baseline", "pooled"):
        for mode in modes:
            records.append(
                {
                    "scope": scope,
                    "target": "adhd",
                    "status": "success",
                    "analysis_mode": mode,
                    "unit_name": "all",
                    "model": "logreg_l1",
                    "selection_mode": "baseline",
                    "primary": mode == "flat",
                    "balanced_accuracy_mean": 0.61,
                }
            )
    output = generate_decoding_summary_report(
        tmp_path / "dataset_summary.html",
        records,
        title="Summary",
        config={
            "conditions": ["EO_baseline", "EC_baseline"],
            "report_asset_urls": _asset_urls(),
        },
    )
    assert [path.name for path in tmp_path.glob("*.html")] == ["dataset_summary.html"]
    html = output.read_text(encoding="utf-8")
    assert "Scientific Overview" in html
    assert "Primary Leaderboard" in html
    titles = [
        "Full Analysis: All Sensors x All Features",
        "Sensor-wise Analyses",
        "Subfamily Analyses: All Sensors",
        "Sensor x Subfamily Analyses",
        "Single Descriptor (all stats): All Sensors",
        "Single Descriptor (all stats) x Single Sensor",
    ]
    first_scope_positions = [html.index(title) for title in titles]
    assert first_scope_positions == sorted(first_scope_positions)
    assert "EO_baseline" in html
    assert "EC_baseline" in html
    assert "POOLED" in html
    assert html.index("EO_baseline") < html.index("EC_baseline") < html.index("POOLED")


def test_classical_decoding_summary_uses_coco_pipe_comparisons(tmp_path):
    figures_dir = tmp_path / "figures"
    specs = [
        {
            "stem": "flat",
            "model": "logreg_l1",
            "context": {
                "scope": "EO_baseline",
                "target": "adhd",
                "analysis_mode": "flat",
                "unit_name": "all",
                "selection_mode": "baseline",
            },
        }
    ]
    for sensor in ("Fp1", "Fp2", "F3", "F4", "Cz"):
        specs.append(
            {
                "stem": f"sensor_{sensor}",
                "model": "logreg_l1",
                "context": {
                    "scope": "EO_baseline",
                    "target": "adhd",
                    "analysis_mode": "sensor",
                    "unit_name": sensor,
                    "selection_mode": "baseline",
                },
            }
        )
    specs.append(
        {
            "stem": "sensor_fp1_sfs",
            "model": "logreg_l1",
            "context": {
                "scope": "EO_baseline",
                "target": "adhd",
                "analysis_mode": "sensor",
                "unit_name": "Fp1",
                "selection_mode": "sfs",
            },
        }
    )
    for subfamily, sensor in (
        ("log_abs", "Fp1"),
        ("log_abs", "Fp2"),
        ("entropy", "Fp1"),
        ("entropy", "Fp2"),
    ):
        specs.append(
            {
                "stem": f"sws_{subfamily}_{sensor}",
                "model": "logreg_l1",
                "context": {
                    "scope": "EO_baseline",
                    "target": "adhd",
                    "analysis_mode": "sensor_within_subfamily",
                    "unit_key": f"{subfamily}_{sensor}",
                    "unit_name": sensor,
                    "subfamily": subfamily,
                    "selection_mode": "baseline",
                },
            }
        )
    for subfamily in ("log_abs", "entropy"):
        specs.append(
            {
                "stem": f"sub_{subfamily}",
                "model": "logreg_l1",
                "context": {
                    "scope": "EO_baseline",
                    "target": "adhd",
                    "analysis_mode": "subfamily",
                    "unit_key": subfamily,
                    "unit_name": subfamily,
                    "subfamily": subfamily,
                    "selection_mode": "baseline",
                },
            }
        )
    specs.extend(
        [
            {
                "stem": "desc_alpha",
                "model": "logreg_l1",
                "context": {
                    "scope": "EO_baseline",
                    "target": "adhd",
                    "analysis_mode": "descriptor",
                    "unit_key": "mean_log_abs_alpha",
                    "unit_name": "mean_log_abs_alpha",
                    "selection_mode": "baseline",
                },
            },
            {
                "stem": "desc_alpha_fp1",
                "model": "logreg_l1",
                "context": {
                    "scope": "EO_baseline",
                    "target": "adhd",
                    "analysis_mode": "descriptor_sensor",
                    "unit_key": "mean_log_abs_alpha_Fp1",
                    "unit_name": "mean_log_abs_alpha",
                    "selection_mode": "baseline",
                },
            },
            {
                "stem": "desc_alpha_fp2",
                "model": "logreg_l1",
                "context": {
                    "scope": "EO_baseline",
                    "target": "adhd",
                    "analysis_mode": "descriptor_sensor",
                    "unit_key": "mean_log_abs_alpha_Fp2",
                    "unit_name": "mean_log_abs_alpha",
                    "selection_mode": "baseline",
                },
            },
        ]
    )
    records, sweep = _run_sweep(tmp_path / "sweep", specs, metrics=("accuracy",))
    output = generate_decoding_summary_report(
        tmp_path / "dataset_summary.html",
        records,
        sweep=sweep,
        title="Summary",
        config={
            "conditions": ["EO_baseline"],
            "run_pooled": False,
            "report_asset_urls": _asset_urls(),
        },
        figures_dir=figures_dir,
    )

    assert not list(figures_dir.glob("*.png"))
    assert [path.name for path in tmp_path.glob("*.html")] == ["dataset_summary.html"]
    html = output.read_text(encoding="utf-8")
    assert "Scientific Overview" in html
    assert "Primary Leaderboard" in html
    assert "Full Analysis: All Sensors x All Features" in html
    assert "Sensor-wise Analyses" in html
    assert "Subfamily Analyses: All Sensors" in html
    assert "Sensor x Subfamily Analyses" in html
    assert "Single Descriptor (all stats): All Sensors" in html
    assert "Single Descriptor (all stats) x Single Sensor" in html
    assert "Feature-Selection Diagnostics" in html
    assert "Model Heatmap" not in html
    assert "Score Spread" not in html
    assert "Comparison Data" not in html
    assert "Sensor-wise Accuracy: EO_baseline" not in html
    assert "Subfamily Accuracy: EO_baseline" not in html
    assert "Sensor x Subfamily Accuracy: EO_baseline" not in html
    assert "Single-Descriptor Accuracy: EO_baseline" not in html
    assert "Single Descriptor x Sensor Accuracy: EO_baseline" not in html
    assert "Per-Result Diagnostics" not in html
    assert "Top Diagnostics" not in html
    assert "Show top selected-feature diagnostics" not in html
    assert "Cross-Validation" not in html
    assert "Download Fold Scores CSV" not in html
    assert "Hyperparameter Tuning" not in html


def test_decoding_summary_keeps_configured_scope_with_no_rows(tmp_path):
    output = generate_decoding_summary_report(
        tmp_path / "summary.html",
        [
            {
                "scope": "EO_baseline",
                "status": "success",
                "analysis_mode": "flat",
                "selection_mode": "baseline",
            }
        ],
        title="Summary",
        config={
            "conditions": ["EO_baseline", "EC_baseline"],
            "run_pooled": False,
            "report_asset_urls": _asset_urls(),
        },
    )
    html = output.read_text(encoding="utf-8")
    assert "EC_baseline" in html
    assert "The full analysis is missing or incomplete." in html


def test_decoding_result_tables_lead_with_scores_and_hide_audit_noise():
    display = display_frame(
        pd.DataFrame(
            [
                {
                    "scope": "EO_baseline",
                    "analysis_mode": "flat",
                    "unit_key": "all",
                    "cohort_signature": "abc123",
                    "output_dir": "/tmp/result",
                    "target": "adhd",
                    "unit_name": "all",
                    "model": "rf",
                    "selection_mode": "baseline",
                    "status": "success",
                    "n_samples": 100,
                    "n_groups": 50,
                    "accuracy_mean": 0.7,
                    "accuracy_std": 0.02,
                    "balanced_accuracy_mean": 0.68,
                    "f1_mean": 0.69,
                    "p_value_fdr": 0.03,
                    "significant_fdr": True,
                }
            ]
        )
    )

    assert list(display.columns) == [
        "Target",
        "Analysis Unit",
        "Model",
        "Feature Selection",
        "Status",
        "N Observations",
        "N Subjects",
        "Accuracy",
        "Accuracy SD",
        "Balanced Accuracy",
        "F1",
        "FDR P Value",
        "FDR Significant",
    ]
    assert "scope" not in display
    assert "cohort_signature" not in display
    assert "output_dir" not in display


def test_decoding_summary_renders_family_scoped_qc(tmp_path):
    output = generate_decoding_summary_report(
        tmp_path / "summary.html",
        [],
        title="Summary",
        config={"report_asset_urls": _asset_urls()},
        qc_results=[
            (
                "EO_baseline",
                QCResult(
                    n_obs_in=6,
                    n_obs_out=6,
                    per_family_dropped={
                        "log_abs_alpha": [
                            SubjectDropRecord(
                                subject_id="0006",
                                outlier_fraction=1.0,
                                n_outlier_features=2.0,
                            )
                        ]
                    },
                    thresholds={"group_by": "measure"},
                ),
            )
        ],
    )

    html = output.read_text(encoding="utf-8")
    assert "Data Quality (QC): EO_baseline" in html
    assert "Conditional Drops by measure" not in html
    assert "Per-Group Retention" in html
    assert "log_abs_alpha" in html
    # The misleading combined "Dropped Subjects" table must NOT appear.
    assert "Dropped Subjects" not in html


def test_decoding_summary_paginates_long_qc_tables(tmp_path):
    per_family_dropped = {
        f"measure_{index:02d}": [
            SubjectDropRecord(
                subject_id=f"{index:04d}",
                outlier_fraction=1.0,
                n_outlier_features=2.0,
            )
        ]
        for index in range(11)
    }
    output = generate_decoding_summary_report(
        tmp_path / "summary.html",
        [],
        title="Summary",
        config={"report_asset_urls": _asset_urls()},
        qc_results=[
            (
                "EO_baseline",
                QCResult(
                    n_obs_in=20,
                    n_obs_out=20,
                    per_family_dropped=per_family_dropped,
                    thresholds={"group_by": "measure"},
                ),
            )
        ],
    )

    html = output.read_text(encoding="utf-8")
    assert html.count('class="interactive-table"') == 1
    assert "Conditional Drops by measure" not in html
    assert "&quot;selector_columns&quot;: [&quot;Group (measure)&quot;]" in html
    assert "&quot;page_size&quot;: 10" in html


def test_decoding_summary_only_shows_features_with_missingness(tmp_path):
    output = generate_decoding_summary_report(
        tmp_path / "summary.html",
        [],
        title="Summary",
        config={"report_asset_urls": _asset_urls()},
        qc_results=[
            (
                "EO_baseline",
                QCResult(
                    feature_missingness=pd.DataFrame(
                        {
                            "column": ["complete_feature", "missing_feature"],
                            "missing_count": [0, 2],
                            "missing_rate": [0.0, 0.1],
                        }
                    )
                ),
            )
        ],
    )

    html = output.read_text(encoding="utf-8")
    assert "Feature Missingness" in html
    assert "missing_feature" in html
    assert "complete_feature" not in html


def test_decoding_summary_omits_zero_feature_missingness(tmp_path):
    output = generate_decoding_summary_report(
        tmp_path / "summary.html",
        [],
        title="Summary",
        config={"report_asset_urls": _asset_urls()},
        qc_results=[
            (
                "EO_baseline",
                QCResult(
                    feature_missingness=pd.DataFrame(
                        {
                            "column": ["complete_feature"],
                            "missing_count": [0],
                            "missing_rate": [0.0],
                        }
                    )
                ),
            )
        ],
    )

    html = output.read_text(encoding="utf-8")
    assert "Feature Missingness" not in html
    assert "complete_feature" not in html


def test_head_to_head_report_includes_grouped_cv_signature(tmp_path):
    bids_root = tmp_path / "BIDS"
    decoding_base = tmp_path / "scratch" / "derivatives" / "decoding"
    result_root = decoding_base / "dataset" / "descriptors"
    (result_root / "runs").mkdir(parents=True)
    (result_root / "config_used.yaml").write_text("representation: epoch\n", encoding="utf-8")
    (result_root / "runs" / "sweep_runs.json").write_text(
        json.dumps(
            [
                {
                    "status": "success",
                    "fit": "eo_flat",
                    "input_mode": "descriptors",
                    "analysis_mode": "flat",
                    "selection_mode": "baseline",
                    "scope": "EO_baseline",
                    "target": "adhd",
                    "model": "logreg",
                    "balanced_accuracy_mean": 0.62,
                    "cv_strategy": "stratified_group_kfold",
                    "effective_n_splits": 5,
                    "cv_random_state": 42,
                    "cohort_signature": "abc123",
                },
                {
                    "status": "success",
                    "fit": "ec_flat",
                    "input_mode": "descriptors",
                    "analysis_mode": "flat",
                    "selection_mode": "baseline",
                    "scope": "EC_baseline",
                    "target": "adhd",
                    "model": "logreg",
                    "balanced_accuracy_mean": 0.6,
                    "cv_strategy": "stratified_group_kfold",
                    "effective_n_splits": 5,
                    "cv_random_state": 42,
                    "cohort_signature": "abc123",
                },
            ]
        ),
        encoding="utf-8",
    )
    pd.DataFrame({"fit": []}).to_parquet(result_root / "folds.parquet")
    embedding_root = decoding_base / "dataset" / "foundation_embeddings"
    (embedding_root / "runs").mkdir(parents=True)
    (embedding_root / "config_used.yaml").write_text("representation: epoch\n", encoding="utf-8")
    (embedding_root / "runs" / "sweep_runs.json").write_text(
        json.dumps(
            [
                {
                    "status": "success",
                    "fit": "eo_cbramod",
                    "input_mode": "foundation_embeddings",
                    "analysis_mode": "flat",
                    "selection_mode": "baseline",
                    "scope": "EO_baseline",
                    "target": "adhd",
                    "model": "ridge",
                    "embedding_model_key": "cbramod",
                    "balanced_accuracy_mean": 0.67,
                    "cv_strategy": "stratified_group_kfold",
                    "effective_n_splits": 5,
                    "cv_random_state": 99,
                    "cohort_signature": "abc123",
                },
                {
                    "status": "success",
                    "fit": "ec_cbramod_none",
                    "input_mode": "foundation_embeddings",
                    "analysis_mode": "flat",
                    "selection_mode": "baseline",
                    "scope": "EC_baseline",
                    "target": "adhd",
                    "model": "ridge",
                    "embedding_model_key": "cbramod",
                    "balanced_accuracy_mean": 0.66,
                    "cv_strategy": "stratified_group_kfold",
                    "effective_n_splits": 5,
                    "cv_random_state": 42,
                    "cohort_signature": "abc123",
                },
                {
                    "status": "success",
                    "fit": "ec_cbramod_leace",
                    "input_mode": "foundation_embeddings",
                    "analysis_mode": "flat",
                    "selection_mode": "baseline",
                    "scope": "EC_baseline",
                    "target": "adhd",
                    "model": "ridge",
                    "embedding_model_key": "cbramod",
                    "transform": "leace",
                    "reduction_mode": "all_dimensions",
                    "balanced_accuracy_mean": 0.63,
                    "cv_strategy": "stratified_group_kfold",
                    "effective_n_splits": 5,
                    "cv_random_state": 42,
                    "cohort_signature": "abc123",
                },
                {
                    "status": "success",
                    "fit": "ec_labram_none",
                    "input_mode": "foundation_embeddings",
                    "analysis_mode": "flat",
                    "selection_mode": "baseline",
                    "scope": "EC_baseline",
                    "target": "adhd",
                    "model": "ridge",
                    "embedding_model_key": "labram",
                    "balanced_accuracy_mean": 0.71,
                    "cv_strategy": "stratified_group_kfold",
                    "effective_n_splits": 5,
                    "cv_random_state": 42,
                    "cohort_signature": "abc123",
                },
                {
                    "status": "success",
                    "fit": "ec_labram_leace",
                    "input_mode": "foundation_embeddings",
                    "analysis_mode": "flat",
                    "selection_mode": "baseline",
                    "scope": "EC_baseline",
                    "target": "adhd",
                    "model": "ridge",
                    "embedding_model_key": "labram",
                    "transform": "leace",
                    "reduction_mode": "all_dimensions",
                    "balanced_accuracy_mean": 0.61,
                    "cv_strategy": "stratified_group_kfold",
                    "effective_n_splits": 5,
                    "cv_random_state": 42,
                    "cohort_signature": "abc123",
                },
            ]
        ),
        encoding="utf-8",
    )
    pd.DataFrame({"fit": []}).to_parquet(embedding_root / "folds.parquet")
    # Direct foundation runs (even legacy linear_probe rows) are excluded from head-to-head.
    foundation_root = decoding_base / "dataset" / "foundation_linear"
    (foundation_root / "runs").mkdir(parents=True)
    (foundation_root / "runs" / "sweep_runs.json").write_text(
        json.dumps(
            [
                {
                    "status": "success",
                    "fit": "eo_labram_linear",
                    "condition": "EO_baseline",
                    "target": "adhd",
                    "model_key": "labram",
                    "train_mode": "linear_probe",
                    "balanced_accuracy_mean": 0.67,
                    "cv_strategy": "stratified_group_kfold",
                    "effective_n_splits": 5,
                    "cv_random_state": 42,
                    "cohort_signature": "abc123",
                }
            ]
        ),
        encoding="utf-8",
    )
    pd.DataFrame({"fit": []}).to_parquet(foundation_root / "folds.parquet")
    for model_key in ("cbramod", "labram"):
        diagnostics_root = (
            get_results_root(bids_root, ResultStage.VARIANCE_DIAGNOSTICS) / "base" / slug(model_key)
        )
        diagnostics_root.mkdir(parents=True)
        diagnostic_values = {
            "none": {
                "subject_probe_linear_balanced_accuracy": 0.82,
                "subject_probe_chance": 0.25,
                "between_subject_excess_over_null": 2.0,
                "marginal_label_excess_over_null": 1.5,
                "total_sample_variance": 100.0,
                "variance_participation_ratio": 8.0,
                "variance_participation_ratio_fraction": 0.8,
            },
            "leace": {
                "subject_probe_linear_balanced_accuracy": 0.55,
                "subject_probe_chance": 0.25,
                "between_subject_excess_over_null": 1.0,
                "marginal_label_excess_over_null": 1.2,
                "total_sample_variance": 70.0,
                "variance_participation_ratio": 6.0,
                "variance_participation_ratio_fraction": 0.6,
            },
        }
        pd.DataFrame(
            [
                {
                    "transform": transform,
                    "cohort_name": "dataset",
                    "population": "clinical_task_subset",
                    "selection_fingerprint": "dataset-selection",
                    "scope": "EC_baseline",
                    "eval_name": "adhd",
                    "target_col": "adhd",
                    "metric": metric,
                    "value": value,
                    "n_subjects": 4,
                    "n_observations": 48,
                    "n_features": 10,
                    "n_constant_features": 0,
                    "design": "nested_subject_within_label",
                }
                for transform, metrics in diagnostic_values.items()
                for metric, value in metrics.items()
            ]
        ).to_csv(diagnostics_root / "variance_diagnostics.csv", index=False)

    outputs = generate_head_to_head_report(
        bids_root=bids_root,
        reports_root=tmp_path / "reports",
        dataset_name="dataset",
        asset_urls=_asset_urls(),
        alignment_diagnostics_cohort_name="dataset",
        alignment_diagnostics_population="clinical_task_subset",
        generate_foundation_transform_report=True,
        derivative_root=decoding_base,
    )
    assert outputs is not None
    comparison_path, report_path = outputs
    comparison = pd.read_csv(comparison_path)
    assert "cv_signature" in comparison
    assert "primary_metric" in comparison
    assert "comparison_family" in comparison
    assert set(comparison["comparison_family"]) == {
        "descriptor_flat_baseline",
        "foundation_embedding_flat_baseline",
    }
    assert "stratified_group_kfold" in comparison.loc[0, "cv_signature"]
    assert comparison.loc[0, "cohort_signature"] == "abc123"
    html = report_path.read_text(encoding="utf-8")
    assert "Head-to-Head Comparison" in html
    assert "Comparison Compatibility" in html
    assert "Paired Comparisons Limited" in html
    assert "Paired Delta vs Descriptor Baseline" in html
    assert "Subject Alignment Diagnostics" not in html
    transform_comparison = pd.read_csv(
        comparison_path.parent / "foundation_transform_comparison.csv"
    )
    assert set(transform_comparison["embedding_model_key"]) == {"cbramod", "labram"}
    assert {
        "cbramod | ridge | none/all_dimensions",
        "cbramod | ridge | leace/all_dimensions",
        "labram | ridge | none/all_dimensions",
        "labram | ridge | leace/all_dimensions",
    } <= set(transform_comparison["model_label"])
    transform_report_path = report_path.with_name("foundation_transform_comparison.html")
    transform_html = transform_report_path.read_text(encoding="utf-8")
    assert "Subject Alignment Diagnostics: cbramod" in transform_html
    assert "Subject Alignment Diagnostics: labram" in transform_html
    assert "Cross-Model Diagnostic Coverage" in transform_html
    assert "Performance-Alignment Trade-off" in transform_html
    assert "Paired transform ranking" in transform_html


def test_head_to_head_ignores_empty_failed_sweep(tmp_path):
    failed_root = tmp_path / "results" / "decoding" / "dataset" / "descriptors"
    (failed_root / "runs").mkdir(parents=True)
    (failed_root / "runs" / "sweep_runs.json").write_text("[]", encoding="utf-8")
    assert (
        generate_head_to_head_report(
            bids_root=tmp_path / "BIDS",
            reports_root=tmp_path / "reports",
            dataset_name="dataset",
            asset_urls=_asset_urls(),
        )
        is None
    )


def test_head_to_head_gives_metadata_runs_their_own_family(tmp_path):
    decoding_base = tmp_path / "results" / "decoding"
    common = {
        "status": "success",
        "analysis_mode": "flat",
        "selection_mode": "baseline",
        "scope": "EO_baseline",
        "target": "adhd",
        "model": "logreg",
        "balanced_accuracy_mean": 0.62,
        "cv_strategy": "stratified_group_kfold",
        "effective_n_splits": 5,
        "cv_random_state": 42,
        "cohort_signature": "same-cohort",
    }
    for name, mode in (("descriptors_cfg-1", "descriptors"), ("metadata_cfg-1", "metadata")):
        run_root = decoding_base / "dataset" / name
        (run_root / "runs").mkdir(parents=True)
        (run_root / "config_used.yaml").write_text("representation: recording\n", encoding="utf-8")
        (run_root / "runs" / "sweep_runs.json").write_text(
            json.dumps([{**common, "fit": f"{mode}_fit", "input_mode": mode}]), encoding="utf-8"
        )
        pd.DataFrame({"fit": []}).to_parquet(run_root / "folds.parquet")

    comparison_path, _ = generate_head_to_head_report(
        bids_root=tmp_path / "BIDS",
        reports_root=tmp_path / "reports",
        dataset_name="dataset",
        asset_urls=_asset_urls(),
        derivative_root=decoding_base,
    )
    comparison = pd.read_csv(comparison_path)
    families = dict(
        zip(comparison["comparison_space"], comparison["comparison_family"], strict=True)
    )
    assert families == {
        "descriptors_cfg-1": "descriptor_flat_baseline",
        "metadata_cfg-1": "metadata_baseline",
    }


def test_head_to_head_child_auc_permutation_p_floor_on_perfect_separation(tmp_path):
    from coco_pipe.decoding import benjamini_hochberg

    from eeg_adhd_epilepsy.analysis.utils.ensemble import evaluate

    decoding_base = tmp_path / "results" / "decoding"
    run_root = decoding_base / "dataset" / "descriptors_cfg-1"
    (run_root / "runs").mkdir(parents=True)
    (run_root / "config_used.yaml").write_text("representation: epoch\n", encoding="utf-8")
    base = {
        "status": "success",
        "input_mode": "descriptors",
        "analysis_mode": "flat",
        "selection_mode": "baseline",
        "scope": "EO",
        "balanced_accuracy_mean": 1.0,
        "cv_strategy": "stratified_group_kfold",
        "effective_n_splits": 4,
        "cv_random_state": 42,
        "cohort_signature": "sig-1",
    }
    records = [
        {**base, "fit": "eo_adhd", "target": "adhd", "model": "logreg"},
        {**base, "fit": "eo_adhd", "target": "adhd", "model": "rf", "balanced_accuracy_mean": 0.5},
        {**base, "fit": "eo_subtype", "target": "subtype", "model": "logreg"},
    ]
    (run_root / "runs" / "sweep_runs.json").write_text(json.dumps(records), encoding="utf-8")
    pd.DataFrame({"fit": []}).to_parquet(run_root / "folds.parquet")

    # 12 children x 2 windows: pair-grouped logreg (perfect), Group-only rf (chance), 3-class (NaN).
    children = [f"c{i:02d}" for i in range(12)]
    labels = [0] * 6 + [1] * 6
    perfect = [0.1 + 0.05 * i for i in range(6)] + [0.6 + 0.05 * i for i in range(6)]
    chance = [0.4 + 0.1 * (i % 2) for i in range(12)]
    pred_rows = [
        {
            "fit": "eo_adhd",
            "Model": model,
            "SampleID": f"{child}_w{w}",
            "Group": f"pair_{idx % 6}" if model == "logreg" else child,
            "Group_id": child if model == "logreg" else None,
            "y_true": y_val,
            "y_pred": y_val,
            "y_proba_0": 1.0 - (mean_p + delta),
            "y_proba_1": mean_p + delta,
            "y_proba_2": np.nan,
        }
        for model, scores in (("logreg", perfect), ("rf", chance))
        for idx, (child, y_val, mean_p) in enumerate(zip(children, labels, scores, strict=True))
        for w, delta in enumerate((-0.02, 0.02))
    ] + [
        {
            "fit": "eo_subtype",
            "Model": "logreg",
            "SampleID": f"{child}_w0",
            "Group": child,
            "y_true": idx % 3,
            "y_pred": idx % 3,
            "y_proba_0": 0.5,
            "y_proba_1": 0.3,
            "y_proba_2": 0.2,
        }
        for idx, child in enumerate(children)
    ]
    pd.DataFrame(pred_rows).to_parquet(run_root / "predictions.parquet")

    comparison_path, _ = generate_head_to_head_report(
        bids_root=tmp_path / "BIDS",
        reports_root=tmp_path / "reports",
        dataset_name="dataset",
        asset_urls=_asset_urls(),
        derivative_root=decoding_base,
    )
    frame = pd.read_csv(comparison_path).set_index(["target", "model"])
    exp = [
        evaluate(
            pd.DataFrame({"child": children, "y": labels, "score": s}),
            n_permutations=1000,
            n_bootstrap=0,
            seed=0,
        )
        for s in (perfect, chance)
    ]
    exp_q, _ = benjamini_hochberg([e["auc_p"] for e in exp])
    assert frame.loc[("adhd", "logreg"), "child_auc"] == pytest.approx(1.0)
    assert frame.loc[("adhd", "logreg"), "child_auc_p"] == pytest.approx(exp[0]["auc_p"])
    assert frame.loc[("adhd", "logreg"), "child_auc_p"] >= 1 / 1001 > 0.0
    assert frame.loc[("adhd", "rf"), "child_auc"] == pytest.approx(exp[1]["auc"])
    assert frame.loc[[("adhd", "logreg"), ("adhd", "rf")], "child_auc_q"].tolist() == pytest.approx(
        exp_q.tolist()
    )
    assert (
        frame.loc[("subtype", "logreg"), ["child_auc", "child_auc_p", "child_auc_q"]].isna().all()
    )
