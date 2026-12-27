"""Aggregate reports for classical and foundation-model decoding sweeps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from coco_pipe.decoding import Sweep, benjamini_hochberg, read_sweep, unit_predictions
from coco_pipe.descriptors import build_descriptor_feature_metadata, feature_columns_of
from coco_pipe.io.quality import QCResult
from coco_pipe.report import (
    HEAD_TO_HEAD_DISPLAY_COLUMNS,
    build_alignment_coverage_section,
    build_alignment_tradeoff_section,
    build_subject_alignment_diagnostics_section,
    collect_comparison_runs,
    enrich_head_to_head_frame,
    make_decoding_report,
    make_foundation_decoding_report,
    make_head_to_head_report,
    normalize_head_to_head_frame,
    prepare_sweep_frame,
)
from coco_pipe.report.core import Section
from coco_pipe.report.qc import build_qc_section

from eeg_adhd_epilepsy.analysis.utils.ensemble import child_column, evaluate
from eeg_adhd_epilepsy.io.bids import ResultStage, get_results_root
from eeg_adhd_epilepsy.io.report_paths import ReportStage, summary_report_dir
from eeg_adhd_epilepsy.reports._common import (
    AlignmentDiagnosticsSpec,
    load_alignment_diagnostics,
)
from eeg_adhd_epilepsy.utils.artifacts import CSV_TEXT_DTYPES


def descriptor_feature_metadata(config: Mapping[str, Any]) -> pd.DataFrame | None:
    """Feature metadata of the configured descriptor table; ``None`` without one."""
    table_path = config.get("descriptor_table_path")
    if not table_path or not Path(str(table_path)).expanduser().exists():
        return None
    path = Path(str(table_path)).expanduser()
    # Reading no column still restores the table's metadata, the feature columns with it.
    return build_descriptor_feature_metadata(
        feature_columns_of(pd.read_parquet(path, columns=[]), path)
    )


def generate_decoding_summary_report(
    output_path: str | Path,
    records: Sequence[Mapping[str, Any]],
    *,
    sweep: Sweep | None = None,
    title: str,
    config: Mapping[str, Any],
    qc_results: Sequence[tuple[str, QCResult]] = (),
    figures_dir: str | Path | None = None,
) -> Path:
    """Generate one ordered analysis section per condition and pooled scope."""
    output = Path(output_path)
    _ = figures_dir  # Retained for API compatibility; coco-pipe embeds figures.
    frame = prepare_sweep_frame(records, scope_from=None, default_scope="all")

    feature_metadata = descriptor_feature_metadata(config)

    metric_label = (
        str(frame["primary_metric_name"].iloc[0])
        if "primary_metric_name" in frame and not frame.empty
        else "unavailable"
    )
    input_mode = config.get("input_mode", "descriptors")

    configured_scopes = [str(value) for value in config.get("conditions", [])]
    if (
        config.get("run_pooled", True)
        and len(configured_scopes) > 1
        and "pooled" not in configured_scopes
    ):
        configured_scopes.append("pooled")
    available_scopes = list(dict.fromkeys(frame["scope"].astype(str))) if not frame.empty else []
    pooled_requested = "pooled" in configured_scopes or "pooled" in available_scopes
    scope_order = [scope for scope in dict.fromkeys(configured_scopes) if scope != "pooled"]
    scope_order.extend(
        scope for scope in available_scopes if scope not in scope_order and scope != "pooled"
    )
    if pooled_requested:
        scope_order.append("pooled")

    qc_sections = []
    for scope, qc_result in qc_results:
        qc_section = build_qc_section(qc_result, compact=True, page_size=10, drop_details=False)
        qc_section.title = f"Data Quality (QC): {scope}"
        qc_sections.append(qc_section)

    make_decoding_report(
        records,
        sweep=sweep,
        frame=frame,
        title=title,
        dataset_name=str(config.get("dataset_name", "dataset")),
        strategy_note=(
            f"Primary metric: {metric_label}. Flat baseline is the primary "
            f"classical result for {input_mode}; non-flat and SFS runs explain "
            "where the signal localizes."
        ),
        pre_sections=qc_sections,
        feature_metadata=feature_metadata,
        scope_order=scope_order,
        detail="summary",
        scope_from=None,
        default_scope="all",
        config=config,
        asset_urls=config.get("report_asset_urls", "inline"),
        output_path=output,
    )

    return output


def generate_foundation_decoding_report(
    output_path: str | Path,
    records: Sequence[Mapping[str, Any]],
    *,
    sweep: Sweep | Mapping[str, Sweep] | None = None,
    title: str,
    config: Mapping[str, Any],
    capability_records: Sequence[Mapping[str, Any]] = (),
    figures_dir: str | Path | None = None,
) -> Path:
    """Render the foundation-decoding sweep report through coco-pipe."""
    output = Path(output_path)
    _ = figures_dir  # Retained for API compatibility; coco-pipe embeds figures.
    frame = prepare_sweep_frame(records, scope_from="condition", default_scope=None)
    if {"model_key", "seed"}.issubset(frame.columns):
        seeded = frame["seed"].notna()
        if seeded.any():
            frame = frame.copy()
            seeds = pd.to_numeric(frame.loc[seeded, "seed"]).astype(int).astype(str)
            frame.loc[seeded, "model_key"] = (
                frame.loc[seeded, "model_key"].astype(str) + "_seed" + seeds
            )
    metric_label = (
        str(frame["primary_metric_name"].iloc[0])
        if "primary_metric_name" in frame and not frame.empty
        else "unavailable"
    )
    make_foundation_decoding_report(
        records,
        sweep=sweep,
        frame=frame,
        capability_records=capability_records,
        title=title,
        dataset_name=str(config.get("dataset_name", "dataset")),
        strategy_note=(
            f"Primary metric: {metric_label}. Full fine-tuning and LoRA "
            "results are reported per model; frozen-embedding decoding lives "
            "in the classical decoding sweeps."
        ),
        per_result_sections=config.get("foundation_report_sections", "compact"),
        config=config,
        asset_urls=config.get("report_asset_urls", "inline"),
        output_path=output,
    )
    return output


def generate_foundation_decoding_comparison(
    *,
    bids_root: str | Path,
    reports_root: str | Path,
    dataset_name: str,
    config: Mapping[str, Any],
    derivative_root: str | Path | None = None,
) -> tuple[Path, Path, Path | None] | None:
    """Aggregate every direct foundation run across models and training modes."""
    decoding_base = (
        Path(derivative_root).expanduser()
        if derivative_root is not None
        else get_results_root(Path(bids_root), ResultStage.DECODING)
    )
    decoding_root = decoding_base / dataset_name
    result_frames: list[pd.DataFrame] = []
    capability_frames: list[pd.DataFrame] = []
    runs: dict[str, Sweep] = {}
    for root in sorted(decoding_root.glob("foundation*")):
        if not root.is_dir() or not (root / "runs" / "sweep_runs.json").is_file():
            continue
        sweep = read_sweep(root)
        frame = sweep.results.copy()
        if frame.empty or not {"model_key", "train_mode"}.issubset(frame.columns):
            continue
        frame["run_variant"] = root.name
        frame["source_run"] = str(root)
        result_frames.append(frame)
        runs[str(root)] = sweep
    for path in sorted(decoding_root.glob("foundation*/capability_matrix.csv")):
        try:
            frame = pd.read_csv(path, dtype=CSV_TEXT_DTYPES)
        except pd.errors.EmptyDataError:
            continue
        if not frame.empty:
            frame["run_variant"] = path.parent.name
            capability_frames.append(frame)

    if not result_frames and not capability_frames:
        return None

    results = pd.concat(result_frames, ignore_index=True) if result_frames else pd.DataFrame()
    capabilities = (
        pd.concat(capability_frames, ignore_index=True) if capability_frames else pd.DataFrame()
    )
    comparison_csv = decoding_root / "foundation_decoding_comparison.csv"
    comparison_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(comparison_csv, index=False)

    capability_csv: Path | None = None
    if not capabilities.empty:
        capability_csv = decoding_root / "foundation_decoding_capabilities.csv"
        capabilities.to_csv(capability_csv, index=False)

    report_path = (
        summary_report_dir(Path(reports_root), ReportStage.DECODING)
        / dataset_name
        / "foundation_decoding_comparison.html"
    )
    generate_foundation_decoding_report(
        report_path,
        results.to_dict("records"),
        sweep=runs or None,
        title=f"Foundation Decoding Comparison: {dataset_name}",
        config={**dict(config), "dataset_name": dataset_name},
        capability_records=capabilities.to_dict("records"),
    )
    return comparison_csv, report_path, capability_csv


def _apply_legacy_head_to_head_migration_policy(
    comparison: pd.DataFrame,
) -> pd.DataFrame:
    """Fill context omitted by result schemas predating transforms and PCA cells.

    The migration is intentionally isolated from report generation. Missing
    ``transform`` means the historical raw representation; missing
    ``reduction_mode`` means the historical unreduced, all-dimensions cell.
    """
    migrated = comparison.copy()
    defaults = {
        "transform": "none",
        "reduction_mode": "all_dimensions",
    }
    for column, default in defaults.items():
        if column not in migrated:
            migrated[column] = default
        else:
            migrated[column] = migrated[column].fillna(default)
    return migrated


def _build_requested_alignment_diagnostics_sections(
    specs: Sequence[AlignmentDiagnosticsSpec],
) -> tuple[list[Section], pd.DataFrame]:
    """Load explicitly requested assessments and render one section per model."""
    identities = [(spec.base_model_key, spec.cohort_name, spec.population) for spec in specs]
    if len(identities) != len(set(identities)):
        raise ValueError("Alignment diagnostics specifications must be unique.")
    sections: list[Section] = []
    loaded_diagnostics: list[pd.DataFrame] = []
    for spec in specs:
        diagnostics = load_alignment_diagnostics(spec)
        diagnostics["model"] = spec.base_model_key
        diagnostics["target"] = diagnostics["eval_name"].astype(str)
        loaded_diagnostics.append(diagnostics)
        section = build_subject_alignment_diagnostics_section(
            diagnostics,
            title=(
                "Subject Alignment Diagnostics"
                if len(specs) == 1
                else f"Subject Alignment Diagnostics: {spec.base_model_key}"
            ),
        )
        if section is None:
            raise ValueError(
                "Requested alignment diagnostics contain no reportable rows for "
                f"base_model_key={spec.base_model_key!r}."
            )
        sections.append(section)
    return (
        sections,
        pd.concat(loaded_diagnostics, ignore_index=True) if loaded_diagnostics else pd.DataFrame(),
    )


_CHILD_AUC_PERMUTATIONS = 1000
_CHILD_AUC_SEED = 0
_COMPARISON_FAMILIES = {
    "descriptors": "descriptor_flat_baseline",
    "foundation_embeddings": "foundation_embedding_flat_baseline",
    "metadata": "metadata_baseline",
}


def _child_auc_from_predictions(predictions: pd.DataFrame) -> tuple[float, float]:
    """Child-level ROC-AUC and one-sided permutation p-value for binary between-child fits."""
    frame = predictions.dropna(axis=1, how="all")
    child_col = child_column(frame)
    proba_cols = {c for c in frame.columns if str(c).startswith("y_proba_")}
    if (
        frame.empty
        or not {child_col, "y_true"}.issubset(frame.columns)
        or proba_cols != {"y_proba_0", "y_proba_1"}
        or frame[[child_col, "y_true", "y_proba_1"]].isna().any().any()
        or set(frame["y_true"]) != {0, 1}
        or not np.isfinite(frame["y_proba_1"].to_numpy(dtype=float)).all()
        or frame.groupby(child_col)["y_true"].nunique().gt(1).any()
    ):
        return np.nan, np.nan
    ucol = "inference_unit" if "inference_unit" in frame.columns else child_col
    # Sort by unit so seeded permutation draws in evaluate stay reproducible without inference_unit.
    units = unit_predictions(frame, unit=ucol, by=()).sort_values(
        ucol, kind="mergesort", ignore_index=True
    )
    metrics = evaluate(
        pd.DataFrame({"child": units[ucol], "y": units["y_true"], "score": units["y_proba_1"]}),
        n_permutations=_CHILD_AUC_PERMUTATIONS,
        n_bootstrap=0,
        seed=_CHILD_AUC_SEED,
    )
    return float(metrics["auc"]), float(metrics["auc_p"])


def _add_child_auc_significance(
    comparison: pd.DataFrame,
    sweeps: Mapping[str, Sweep],
) -> pd.DataFrame:
    """Attach child-level ROC-AUC, permutation p-value, and within-(target, representation) BH q."""
    enriched = comparison.copy()
    enriched["child_auc"] = np.nan
    enriched["child_auc_p"] = np.nan
    enriched["child_auc_q"] = np.nan
    if enriched.empty or not {"source_run", "fit", "model"}.issubset(enriched.columns):
        return enriched

    preds_by_key: dict[tuple[str, str, str], pd.DataFrame] = {}
    for source_run, run_rows in enriched.groupby("source_run", sort=False):
        sweep = sweeps.get(str(source_run))
        if sweep is None or not (sweep.root / "predictions.parquet").is_file():
            continue
        fit_ids = run_rows["fit"].dropna().astype(str).unique().tolist()
        if not fit_ids:
            continue
        preds = sweep.predictions(pd.DataFrame({"fit": fit_ids, "status": "success"}))
        if preds.empty or "Model" not in preds.columns:
            continue
        for (fit_id, model_name), part in preds.groupby(
            [preds["fit"].astype(str), preds["Model"].astype(str)], sort=False
        ):
            preds_by_key[(str(source_run), fit_id, model_name)] = part

    aucs, ps = [], []
    for source_run, fit_id, model in zip(
        enriched["source_run"], enriched["fit"], enriched["model"], strict=True
    ):
        part = (
            preds_by_key.get((str(source_run), str(fit_id), str(model)))
            if pd.notna(source_run) and pd.notna(fit_id) and pd.notna(model)
            else None
        )
        auc_val, p_val = _child_auc_from_predictions(part) if part is not None else (np.nan, np.nan)
        aucs.append(auc_val)
        ps.append(p_val)
    enriched["child_auc"] = aucs
    enriched["child_auc_p"] = ps

    group_cols = [c for c in ("target", "representation") if c in enriched.columns]
    groups = (
        [enriched.index]
        if not group_cols
        else [group.index for _, group in enriched.groupby(group_cols, dropna=False)]
    )
    for index in groups:
        q_values, _ = benjamini_hochberg(enriched.loc[index, "child_auc_p"].to_numpy(dtype=float))
        enriched.loc[index, "child_auc_q"] = q_values
    return enriched


def _run_representation(run_dir: str | Path) -> str:
    """The representation (epoch or recording) a decoding run folder was fitted at (the
    loader's default, recording, when its config names none)."""
    config = yaml.safe_load((Path(run_dir) / "config_used.yaml").read_text(encoding="utf-8"))
    return str(config.get("representation", "recording"))


def _generate_foundation_transform_comparison(
    comparison: pd.DataFrame,
    *,
    decoding_root: Path,
    report_output: Path,
    dataset_name: str,
    alignment_sections: Sequence[Section],
    alignment_diagnostics: pd.DataFrame,
    asset_urls: dict[str, str] | str | None,
    sweeps: Mapping[str, Sweep] | None = None,
) -> tuple[Path, Path] | None:
    """Write the same-decoder transform/PCA comparison against raw embeddings."""
    foundation = comparison[
        comparison["comparison_family"] == "foundation_embedding_flat_baseline"
    ].copy()
    baseline = (foundation["transform"] == "none") & (
        foundation["reduction_mode"] == "all_dimensions"
    )
    if foundation.empty or not baseline.any() or not (~baseline).any():
        return None
    if "embedding_model_key" not in foundation or foundation["embedding_model_key"].isna().any():
        raise ValueError(
            "Foundation transform comparisons require embedding_model_key on every row."
        )

    foundation["embedding_model_key"] = foundation["embedding_model_key"].astype(str)
    foundation["decoder_model"] = (
        foundation["model"].astype(str) if "model" in foundation else "model"
    )
    foundation["comparison_family"] = "foundation_transform"
    foundation.loc[baseline, "comparison_family"] = "foundation_none_all_dimensions"
    foundation["model"] = (
        foundation["embedding_model_key"]
        + " | "
        + foundation["decoder_model"]
        + " | "
        + foundation["transform"].astype(str)
        + "/"
        + foundation["reduction_mode"].astype(str)
    )
    performance = foundation[foundation["reduction_mode"].astype(str) == "all_dimensions"].copy()
    performance["model"] = performance["embedding_model_key"]
    performance["decoder"] = performance["decoder_model"]
    performance["performance"] = performance["primary_metric"]
    diagnostic_sections: list[Section] = []
    coverage_section = build_alignment_coverage_section(alignment_diagnostics)
    if coverage_section is not None:
        diagnostic_sections.append(coverage_section)
    for representation, rows in performance.groupby("representation"):
        tradeoff_section = build_alignment_tradeoff_section(
            rows.loc[:, ["model", "decoder", "transform", "scope", "target", "performance"]],
            alignment_diagnostics,
            title=f"Performance-Alignment Trade-off: {representation} level",
        )
        if tradeoff_section is not None:
            diagnostic_sections.append(tradeoff_section)
    display_columns = (
        "embedding_model_key",
        "representation",
        *HEAD_TO_HEAD_DISPLAY_COLUMNS,
        "child_auc",
        "child_auc_p",
        "child_auc_q",
        "transform",
        "reduction_mode",
    )
    foundation = enrich_head_to_head_frame(foundation)
    foundation_csv = decoding_root / "foundation_transform_comparison.csv"
    normalize_head_to_head_frame(
        foundation,
        display_columns=display_columns,
    ).to_csv(foundation_csv, index=False)
    foundation_report = report_output.with_name("foundation_transform_comparison.html")
    make_head_to_head_report(
        foundation,
        baseline_family="foundation_none_all_dimensions",
        sweeps=sweeps,
        group_columns=(
            "scope",
            "target",
            "representation",
            "embedding_model_key",
            "decoder_model",
        ),
        title=f"Foundation Transform Comparison: {dataset_name}",
        table_title="Erasure and reduction cells",
        intro=(
            "Each foundation-model and decoder pair is matched to its own raw, "
            "all-dimensions cell. Deltas therefore measure label performance "
            "after subject erasure or PCA without crossing embedding spaces or "
            "changing the decoder family."
        ),
        paired_delta_title="Paired Delta vs Raw Foundation Embeddings",
        display_columns=display_columns,
        config={"dataset_name": dataset_name},
        asset_urls=asset_urls,
        extra_sections=[*diagnostic_sections, *alignment_sections],
        output_path=foundation_report,
    )
    return foundation_csv, foundation_report


def generate_head_to_head_report(
    *,
    bids_root: str | Path,
    reports_root: str | Path,
    dataset_name: str,
    asset_urls: dict[str, str] | str | None = "inline",
    alignment_diagnostics_cohort_name: str | None = None,
    alignment_diagnostics_population: str | None = None,
    generate_foundation_transform_report: bool = False,
    derivative_root: str | Path | None = None,
    variance_diagnostics_root: str | Path | None = None,
    desc: str = "base",
) -> tuple[Path, Path] | None:
    """Compare primary classical descriptor and saved-embedding baselines in one table.

    When an exact diagnostic cohort and population are requested, every explicit
    ``embedding_model_key`` represented by saved-embedding results gets its own
    section, read from ``variance_diagnostics_root`` (default: the results root next to
    ``bids_root``) for the epoch variant ``desc``. Model identities are never inferred
    from paths or display labels.
    """
    bids_root = Path(bids_root)
    # Classical and foundation runs share one decoding derivative tree; they are
    # distinguished by their sweep record schemas, not separate roots.
    decoding_base = (
        Path(derivative_root).expanduser()
        if derivative_root is not None
        else get_results_root(bids_root, ResultStage.DECODING)
    )
    decoding_root = decoding_base / dataset_name
    if not decoding_root.exists():
        return None

    def _comparison_family(frame: pd.DataFrame, _root: Path) -> str:
        return _COMPARISON_FAMILIES[str(frame["input_mode"].dropna().iloc[0])]

    comparison = collect_comparison_runs(
        [
            {
                "roots": sorted(
                    path
                    for path in decoding_root.iterdir()
                    if path.is_dir() and (path / "runs" / "sweep_runs.json").is_file()
                ),
                "filters": {
                    "status": "success",
                    "analysis_mode": "flat",
                    "selection_mode": "baseline",
                },
                "family": _comparison_family,
                "columns": {"representation": lambda _, root: _run_representation(root)},
            },
        ]
    )
    if comparison.empty:
        return None

    report_output = (
        summary_report_dir(Path(reports_root), ReportStage.DECODING)
        / dataset_name
        / "head_to_head_comparison.html"
    )
    comparison = enrich_head_to_head_frame(comparison)
    comparison = _apply_legacy_head_to_head_migration_policy(comparison)

    alignment_diagnostics: list[AlignmentDiagnosticsSpec] = []
    if (
        alignment_diagnostics_cohort_name is not None
        or alignment_diagnostics_population is not None
    ):
        if not alignment_diagnostics_cohort_name or not alignment_diagnostics_population:
            raise ValueError(
                "Foundation alignment diagnostics require both cohort_name and population."
            )
        foundation = comparison[
            comparison["comparison_family"] == "foundation_embedding_flat_baseline"
        ]
        if not foundation.empty:
            if "embedding_model_key" not in foundation:
                raise ValueError(
                    "Foundation alignment diagnostics require embedding_model_key on every row."
                )
            model_keys = foundation["embedding_model_key"]
            if model_keys.isna().any() or model_keys.astype(str).str.strip().eq("").any():
                raise ValueError(
                    "Foundation alignment diagnostics require embedding_model_key on every row."
                )
            alignment_diagnostics = [
                AlignmentDiagnosticsSpec(
                    base_model_key=model_key,
                    cohort_name=alignment_diagnostics_cohort_name,
                    population=alignment_diagnostics_population,
                    root=(
                        Path(variance_diagnostics_root)
                        if variance_diagnostics_root is not None
                        else get_results_root(bids_root, ResultStage.VARIANCE_DIAGNOSTICS)
                    ),
                    desc=desc,
                )
                for model_key in sorted(model_keys.astype(str).unique())
            ]
    (
        alignment_sections,
        alignment_diagnostics_frame,
    ) = _build_requested_alignment_diagnostics_sections(alignment_diagnostics)
    sweeps = {
        str(run_dir): read_sweep(run_dir)
        for run_dir in sorted({Path(p) for p in comparison["source_run"].dropna().astype(str)})
        if (run_dir / "runs" / "sweep_runs.json").is_file()
    }
    comparison = _add_child_auc_significance(comparison, sweeps)

    display_columns = (
        "representation",
        *HEAD_TO_HEAD_DISPLAY_COLUMNS,
        "child_auc",
        "child_auc_p",
        "child_auc_q",
    )
    derivative_output = decoding_root / "head_to_head_comparison.csv"
    derivative_output.parent.mkdir(parents=True, exist_ok=True)
    normalize_head_to_head_frame(comparison, display_columns=display_columns).to_csv(
        derivative_output, index=False
    )

    make_head_to_head_report(
        comparison,
        baseline_family="descriptor_flat_baseline",
        sweeps=sweeps or None,
        group_columns=("scope", "target", "representation", "transform", "reduction_mode"),
        display_columns=display_columns,
        title=f"Head-to-Head Decoding: {dataset_name}",
        table_title="Descriptors vs. Frozen Embeddings",
        intro=(
            "Primary flat baseline results for EEG descriptors and frozen "
            "foundation embeddings are shown together. Direct fine-tuning, "
            "LoRA, SFS, and feature sweeps remain separate or exploratory. "
            "Compare rows only when their grouped-CV and cohort signatures match."
        ),
        paired_delta_title="Paired Delta vs Descriptor Baseline",
        config={"dataset_name": dataset_name},
        asset_urls=asset_urls,
        output_path=report_output,
    )

    if generate_foundation_transform_report:
        _generate_foundation_transform_comparison(
            comparison,
            decoding_root=decoding_root,
            report_output=report_output,
            dataset_name=dataset_name,
            alignment_sections=alignment_sections,
            alignment_diagnostics=alignment_diagnostics_frame,
            asset_urls=asset_urls,
            sweeps=sweeps or None,
        )
    return derivative_output, report_output
