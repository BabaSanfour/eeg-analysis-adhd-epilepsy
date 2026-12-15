"""Assemble decoding summary figures from YAML configuration and derived tables."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from eeg_adhd_epilepsy.analysis.decoding_figure_inputs import (
    build_figure_numbers,
    load_figure_tables,
)
from eeg_adhd_epilepsy.io.decoding_tables import load_figure_config, write_table
from eeg_adhd_epilepsy.viz.child_histograms_panel import draw_child_histograms_panel
from eeg_adhd_epilepsy.viz.cloud_panel import draw_cloud_panel
from eeg_adhd_epilepsy.viz.cohort_panel import draw_cohort_panel
from eeg_adhd_epilepsy.viz.decoding_style import MM_PER_INCH, SURFACE, pub_style
from eeg_adhd_epilepsy.viz.score_panel import draw_score_panel
from eeg_adhd_epilepsy.viz.utils import save_fig
from eeg_adhd_epilepsy.viz.workflow_panel import draw_workflow_panel

__all__ = ["build_decoding_figure", "build_fair_score_figure", "main"]


def _title_x(pcfg: Mapping[str, Any]) -> float:
    left, right = float(pcfg["box"][0]), float(pcfg["box"][1])
    return (
        0.0
        if "title_left" not in pcfg
        else (float(pcfg["title_left"]) - left) / max(1e-6, right - left)
    )


def _draw_panel(
    fig: Figure,
    pcfg: Mapping[str, Any],
    tables: Mapping[str, Any],
    by_id: Mapping[str, Mapping[str, Any]],
    *,
    show_fair: bool | None = None,
) -> None:
    l_x, r_x, t_y, b_y = (float(v) for v in pcfg["box"])
    gs = gridspec.GridSpec(1, 1, figure=fig, left=l_x, right=r_x, top=t_y, bottom=b_y)
    ptype, tx = str(pcfg["type"]), _title_x(pcfg)
    if ptype == "cohort":
        draw_cohort_panel(fig, gs[0, 0], pcfg, tables["cohort_counts"])
    elif ptype == "workflow":
        draw_workflow_panel(fig.add_subplot(gs[0, 0]), pcfg, tables["schematic_counts"])
    elif ptype == "score":
        draw_score_panel(
            fig, gs[0, 0], pcfg, tables["chance_summary"], title_x=tx, show_fair=show_fair
        )
    elif ptype == "histograms":
        draw_child_histograms_panel(fig, gs[0, 0], pcfg, tables["histogram_data"], title_x=tx)
    elif ptype == "cloud":
        pk_cfg = by_id.get(str(pcfg.get("peaks_from_panel", "")))
        draw_cloud_panel(
            fig.add_subplot(gs[0, 0]),
            pcfg,
            tables["analysis_summaries"],
            tables.get("chance_summary"),
            pk_cfg,
        )
    else:
        raise ValueError(f"Unknown panel type: {ptype!r}")


def _save_pair(fig: Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    pdf_p = save_fig(fig, out_dir / f"{stem}.pdf", dpi=400, bbox_inches=None, close=False)
    png_p = save_fig(fig, out_dir / f"{stem}.png", dpi=300, bbox_inches=None, close=True)
    return pdf_p, png_p


def build_decoding_figure(
    config: Mapping[str, Any], tables: Mapping[str, Any]
) -> tuple[Path, Path, Path]:
    """Render every configured panel directly from ``tables`` and write the audit CSV."""
    fcfg, out = config["figure"], config["outputs"]
    figsize = (float(fcfg["width_mm"]) / MM_PER_INCH, float(fcfg["height_mm"]) / MM_PER_INCH)
    by_id = {str(p["id"]): p for p in config["panels"]}
    with pub_style():
        fig = plt.figure(figsize=figsize, facecolor=SURFACE)
        for pcfg in config["panels"]:
            _draw_panel(fig, pcfg, tables, by_id)
        pdf_p, png_p = _save_pair(fig, out["output_dir"], out["figure_stem"])
    csv_p = write_table("figure_numbers", build_figure_numbers(config, tables), out["numbers_csv"])
    return pdf_p, png_p, csv_p


def build_fair_score_figure(
    config: Mapping[str, Any], tables: Mapping[str, Any]
) -> tuple[Path, Path]:
    """Render all score panels from ``config`` with five-part fair scores and 95% CIs enabled."""
    panels = [p for p in config["panels"] if str(p["type"]) == "score"]
    w_in = float(config["figure"]["width_mm"]) / MM_PER_INCH
    h_in = max(86.0, 26.0 + 12.0 * sum(len(p["rows"]) for p in panels)) / MM_PER_INCH
    out = config["outputs"]
    with pub_style():
        fig = plt.figure(figsize=(w_in, h_in), facecolor=SURFACE)
        n = max(1, len(panels))
        span = (0.90 - 0.12 - 0.08 * (n - 1)) / n
        for i, pcfg in enumerate(panels):
            top = 0.90 - i * (span + 0.08)
            box = [float(pcfg["box"][0]), float(pcfg["box"][1]), top, top - span]
            _draw_panel(fig, {**pcfg, "box": box}, tables, {}, show_fair=True)
        return _save_pair(fig, out["output_dir"], out["fair_twin_stem"])


def main(argv: Sequence[str] | None = None) -> tuple[Path, Path, Path]:
    """CLI entry point registered as ``eeg-decoding-figure``."""
    p = argparse.ArgumentParser(description="Render a decoding summary figure from YAML config.")
    p.add_argument("--config", type=Path, required=True)
    cfg = load_figure_config(p.parse_args(argv).config)
    tables = load_figure_tables(cfg)
    outputs = build_decoding_figure(cfg, tables)
    if cfg["outputs"]["write_fair_twin"]:
        build_fair_score_figure(cfg, tables)
    return outputs


if __name__ == "__main__":
    main()
