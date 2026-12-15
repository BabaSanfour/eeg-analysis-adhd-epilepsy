"""Assemble decoding summary figures from YAML configuration and derived tables."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from eeg_adhd_epilepsy.analysis.decoding_figure_inputs import prepare_figure_data
from eeg_adhd_epilepsy.io.decoding_tables import load_figure_config, write_figure_numbers
from eeg_adhd_epilepsy.viz.child_histograms_panel import draw_child_histograms_panel
from eeg_adhd_epilepsy.viz.cloud_panel import draw_cloud_panel
from eeg_adhd_epilepsy.viz.cohort_panel import draw_cohort_panel
from eeg_adhd_epilepsy.viz.decoding_style import MM_PER_INCH, SURFACE, pub_style
from eeg_adhd_epilepsy.viz.score_panel import draw_score_panel
from eeg_adhd_epilepsy.viz.utils import save_fig
from eeg_adhd_epilepsy.viz.workflow_panel import draw_workflow_panel

__all__ = ["build_decoding_figure", "build_fair_score_figure", "main"]


def _panel_title_x(panel_cfg: Mapping[str, Any]) -> float:
    left, right = float(panel_cfg["box"][0]), float(panel_cfg["box"][1])
    if "title_left" not in panel_cfg:
        return 0.0
    return (float(panel_cfg["title_left"]) - left) / max(1e-6, right - left)


def _draw_panel(
    fig: Figure,
    panel_cfg: Mapping[str, Any],
    panel_data: Mapping[str, Any],
    *,
    show_fair: bool | None = None,
) -> None:
    left, right, top, bottom = (float(v) for v in panel_cfg["box"])
    gs = gridspec.GridSpec(1, 1, figure=fig, left=left, right=right, top=top, bottom=bottom)
    ptype = str(panel_cfg["type"])
    if ptype == "cohort":
        draw_cohort_panel(fig, gs[0, 0], panel_data)
    elif ptype == "workflow":
        draw_workflow_panel(fig.add_subplot(gs[0, 0]), panel_data)
    elif ptype == "score":
        draw_score_panel(
            fig, gs[0, 0], panel_data, title_x=_panel_title_x(panel_cfg), show_fair=show_fair
        )
    elif ptype == "histograms":
        draw_child_histograms_panel(fig, gs[0, 0], panel_data, title_x=_panel_title_x(panel_cfg))
    elif ptype == "cloud":
        draw_cloud_panel(fig.add_subplot(gs[0, 0]), panel_data)
    else:
        raise ValueError(f"Unknown panel type: {ptype!r}")


def _save_pdf_and_png(fig: Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    pdf_path = save_fig(fig, out_dir / f"{stem}.pdf", dpi=400, bbox_inches=None, close=False)
    png_path = save_fig(fig, out_dir / f"{stem}.png", dpi=300, bbox_inches=None, close=True)
    return pdf_path, png_path


def build_decoding_figure(
    config: Mapping[str, Any],
    figure_data: Mapping[str, Mapping[str, Any]],
    numbers_df: pd.DataFrame,
) -> tuple[Path, Path, Path]:
    """Render every configured panel and write the precomputed numbers table to CSV."""
    fig_cfg, outputs = config["figure"], config["outputs"]
    figsize = (float(fig_cfg["width_mm"]) / MM_PER_INCH, float(fig_cfg["height_mm"]) / MM_PER_INCH)
    with pub_style():
        fig = plt.figure(figsize=figsize, facecolor=SURFACE)
        for panel_cfg in config["panels"]:
            _draw_panel(fig, panel_cfg, figure_data[str(panel_cfg["id"])])
        pdf_path, png_path = _save_pdf_and_png(fig, outputs["output_dir"], outputs["figure_stem"])
    numbers_csv = write_figure_numbers(numbers_df, outputs["numbers_csv"])
    return pdf_path, png_path, numbers_csv


def build_fair_score_figure(
    config: Mapping[str, Any],
    figure_data: Mapping[str, Mapping[str, Any]],
) -> tuple[Path, Path]:
    """Render all score panels from ``config`` with five-part fair scores and 95% CIs enabled."""
    score_panels = [p for p in config["panels"] if str(p["type"]) == "score"]
    width_in = float(config["figure"]["width_mm"]) / MM_PER_INCH
    total_rows = sum(len(figure_data[str(p["id"])]["rows"]) for p in score_panels)
    height_in = max(86.0, 26.0 + 12.0 * total_rows) / MM_PER_INCH
    outputs = config["outputs"]

    with pub_style():
        fig = plt.figure(figsize=(width_in, height_in), facecolor=SURFACE)
        n_panels = max(1, len(score_panels))
        top_edge, bot_edge, gap = 0.90, 0.12, 0.08
        span = (top_edge - bot_edge - gap * (n_panels - 1)) / n_panels
        for idx, panel_cfg in enumerate(score_panels):
            top = top_edge - idx * (span + gap)
            box = [float(panel_cfg["box"][0]), float(panel_cfg["box"][1]), top, top - span]
            _draw_panel(
                fig, {**panel_cfg, "box": box}, figure_data[str(panel_cfg["id"])], show_fair=True
            )
        return _save_pdf_and_png(fig, outputs["output_dir"], outputs["fair_twin_stem"])


def main(argv: Sequence[str] | None = None) -> tuple[Path, Path, Path]:
    """CLI entry point registered as ``eeg-decoding-figure``."""
    parser = argparse.ArgumentParser(
        description="Render a decoding summary figure from a YAML configuration."
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)

    config = load_figure_config(args.config)
    figure_data, numbers_df = prepare_figure_data(config)
    outputs = build_decoding_figure(config, figure_data, numbers_df)
    if config["outputs"]["write_fair_twin"]:
        build_fair_score_figure(config, figure_data)
    return outputs


if __name__ == "__main__":
    main()
