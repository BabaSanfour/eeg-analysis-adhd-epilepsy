"""Assemble the cohort and comorbidity decoding figure from derived tables."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import pandas as pd

from eeg_adhd_epilepsy.io.decoding_tables import (
    DecodingFigureConfig,
    load_figure_config,
    read_analysis_summaries,
    read_chance_summary,
    read_child_scores,
    read_cohort_counts,
    read_schematic_counts,
    write_figure_numbers,
)
from eeg_adhd_epilepsy.viz.child_histograms_panel import draw_child_histograms_panel
from eeg_adhd_epilepsy.viz.cloud_panel import draw_cloud_panel
from eeg_adhd_epilepsy.viz.cohort_panel import draw_cohort_panel
from eeg_adhd_epilepsy.viz.decoding_style import (
    COMORBIDITY_ROW_SPECS,
    HEIGHT_204MM_IN,
    SURFACE,
    WIDTH_183MM_IN,
    pub_style,
    save_figure,
)
from eeg_adhd_epilepsy.viz.score_panel import draw_score_panel
from eeg_adhd_epilepsy.viz.workflow_panel import draw_workflow_panel

__all__ = ["build_decoding_cohort_figure", "build_fair_score_figure", "main"]


def build_decoding_cohort_figure(
    config: DecodingFigureConfig,
    *,
    summaries: pd.DataFrame,
    chance_df: pd.DataFrame,
) -> tuple[Path, Path, Path]:
    """Render the five-panel cohort and comorbidity decoding figure and write plotted numbers."""
    cohort = read_cohort_counts(config)
    desc_rows = summaries.loc[
        (summaries["target"] == "med_adhd_vs_ctrl") & (summaries["kind"] == "descriptors")
    ].dropna(subset=["cohort", "n_children", "child_auc"])
    schematic = read_schematic_counts(config, n_target_analyses=len(desc_rows))
    histograms = read_child_scores(config.histogram_meta_json)

    with pub_style():
        fig = plt.figure(figsize=(WIDTH_183MM_IN, HEIGHT_204MM_IN), facecolor=SURFACE)
        gs_r1 = gridspec.GridSpec(
            1,
            2,
            figure=fig,
            left=0.025,
            right=0.986,
            top=0.976,
            bottom=0.676,
            width_ratios=[0.4705, 0.5295],
            wspace=0.06,
        )
        left_c, left_d, right_d = 0.128, 0.070, 0.618
        gs_r2 = gridspec.GridSpec(
            1, 1, figure=fig, left=left_c, right=0.986, top=0.634, bottom=0.314
        )
        gs_d = gridspec.GridSpec(
            1, 1, figure=fig, left=left_d, right=right_d, top=0.236, bottom=0.052
        )
        gs_e = gridspec.GridSpec(1, 1, figure=fig, left=0.680, right=0.986, top=0.236, bottom=0.052)

        rows_a = draw_cohort_panel(fig, gs_r1[0, 0], cohort)
        rows_b = draw_workflow_panel(fig.add_subplot(gs_r1[0, 1]), schematic)
        rows_c, matched_peaks = draw_score_panel(
            fig,
            gs_r2[0, 0],
            COMORBIDITY_ROW_SPECS,
            summaries,
            chance_df,
            title_x=(0.025 - left_c) / (0.986 - left_c),
            show_fair=False,
            coverage_fraction=config.coverage_fraction,
            source_file=str(config.chance_summary_parquet),
        )
        rows_d = draw_child_histograms_panel(
            fig, gs_d[0, 0], histograms, rows_c, title_x=(0.025 - left_d) / (right_d - left_d)
        )
        rows_e = draw_cloud_panel(
            fig.add_subplot(gs_e[0, 0]),
            summaries,
            matched_peaks,
            source_file=config.analysis_summary_glob,
        )
        pdf_path, png_path = save_figure(fig, config.output_dir, config.figure_stem)

    numbers_csv = write_figure_numbers(
        rows_a + rows_b + rows_c + rows_d + rows_e, config.numbers_csv
    )
    return pdf_path, png_path, numbers_csv


def build_fair_score_figure(
    config: DecodingFigureConfig,
    *,
    summaries: pd.DataFrame,
    chance_df: pd.DataFrame,
) -> tuple[Path, Path]:
    """Render the five-part out-of-fold fair-score figure alongside highest AUC."""
    left_margin = 0.130
    with pub_style():
        fig = plt.figure(figsize=(WIDTH_183MM_IN, 86.0 / 25.4), facecolor=SURFACE)
        gs = gridspec.GridSpec(
            1, 1, figure=fig, left=left_margin, right=0.985, top=0.89, bottom=0.14
        )
        draw_score_panel(
            fig,
            gs[0, 0],
            COMORBIDITY_ROW_SPECS,
            summaries,
            chance_df,
            title="Five-part fair scores and 95% intervals (comorbidity groups)",
            title_x=(0.020 - left_margin) / (0.985 - left_margin),
            show_fair=True,
            coverage_fraction=config.coverage_fraction,
            source_file=str(config.chance_summary_parquet),
        )
        return save_figure(fig, config.output_dir, config.fair_twin_stem)


def main(argv: Sequence[str] | None = None) -> tuple[Path, Path, Path]:
    """CLI entry point registered as ``eeg-decoding-figure``."""
    parser = argparse.ArgumentParser(
        description="Render the cohort and comorbidity decoding figure from a YAML configuration."
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)

    config = load_figure_config(args.config)
    summaries = read_analysis_summaries(config.analysis_summary_glob)
    chance_df = read_chance_summary(config.chance_summary_parquet)
    outputs = build_decoding_cohort_figure(config, summaries=summaries, chance_df=chance_df)
    if config.write_fair_twin:
        build_fair_score_figure(config, summaries=summaries, chance_df=chance_df)
    return outputs


if __name__ == "__main__":
    main()
