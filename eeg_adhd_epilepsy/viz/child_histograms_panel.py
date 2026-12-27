"""Mirrored per-child model score histograms reading precomputed bin percentages."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import matplotlib.gridspec as gridspec
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec

from eeg_adhd_epilepsy.viz.decoding_style import (
    COL_GREY,
    COL_HIST_NEG,
    COL_MID_GREY,
    COL_SLATE,
    INK,
    INK_SEC,
    font_pt,
    resolve_color,
)

__all__ = ["draw_child_histograms_panel"]


def _draw_header(
    ax: Axes, spec: Mapping[str, Any], dist: Mapping[str, Any], panel_cfg: Mapping[str, Any]
) -> None:
    ax.axis("off")
    ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    above, grp = bool(dist["above_chance"]), str(spec["label"]).split("\n")
    hcol = INK if above else INK_SEC
    if len(grp) >= 2:
        lines = [
            (0.90, grp[0], "bold", hcol),
            (0.65, grp[1], "bold", hcol),
            (0.40, str(dist["cell_label"]), "normal", INK_SEC),
        ]
    else:
        lines = [
            (0.90, grp[0], "bold", hcol),
            (0.65, f"{dist['scope_label']},", "normal", INK_SEC),
            (0.40, str(dist["matched_label"]), "normal", INK_SEC),
        ]
    flag = (
        str(panel_cfg["flagged_template"]).format(pct=round(float(dist["pct_adhd_flagged"])))
        if above
        else str(panel_cfg["not_above_chance_label"])
    )
    lines.append((0.13, flag, "bold", resolve_color(str(spec["color"])) if above else COL_GREY))
    for y_l, txt, fw, col in lines:
        ax.text(0.50, y_l, txt, fontweight=fw, color=col, ha="center", va="center", clip_on=False)


def _draw_bars(
    ax: Axes,
    spec: Mapping[str, Any],
    dist: Mapping[str, Any],
    p_pos: np.ndarray,
    p_neg: np.ndarray,
    geom: Mapping[str, Any],
    idx: int,
    n_cols: int,
    panel_cfg: Mapping[str, Any],
) -> None:
    above = bool(dist["above_chance"])
    ax.set(xlim=(geom["lo_x"], geom["hi_x"]), ylim=(-geom["y_half"], geom["y_half"]))
    pos_fc = resolve_color(str(spec["color"])) if above else COL_MID_GREY
    ax.bar(
        geom["centers"],
        p_pos,
        width=geom["bw"] * 0.90,
        color=pos_fc,
        edgecolor=INK if above else COL_SLATE,
        lw=0.30,
        zorder=2.5,
    )
    ax.bar(
        geom["centers"],
        -p_neg,
        width=geom["bw"] * 0.90,
        color=COL_HIST_NEG,
        edgecolor=COL_GREY,
        lw=0.30,
        zorder=2.5,
    )
    ax.axhline(0.0, color=INK, lw=0.55, zorder=3.0)
    ax.axvline(
        float(dist["threshold_at_80_non_adhd"]),
        color=INK if above else COL_MID_GREY,
        ls="--",
        lw=0.80,
        zorder=4.0,
    )
    ax.set_xticks(geom["xticks"])
    ax.set_xticklabels([f"{v:.1f}" for v in geom["xticks"]], color=INK_SEC)
    ax.tick_params(axis="x", length=1.8, width=0.5, pad=1.4)
    if idx == 0:
        ax.set_yticks(geom["yticks"])
        ax.set_yticklabels([str(abs(v)) for v in geom["yticks"]], color=INK)
        ax.tick_params(axis="y", length=1.8, width=0.5, pad=1.4)
        ax.set_ylabel(
            str(panel_cfg["ylabel"]),
            fontsize=font_pt("base"),
            color=INK,
            labelpad=2.2,
            linespacing=1.02,
        )
    else:
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
    if idx == n_cols // 2:
        ax.set_xlabel(str(panel_cfg["xlabel"]), color=INK, labelpad=2.2)


def draw_child_histograms_panel(
    fig: Figure,
    subspec: SubplotSpec,
    panel_cfg: Mapping[str, Any],
    prepared: Mapping[str, Any],
    *,
    title_x: float = 0.0,
) -> None:
    """Draw mirrored per-child score histograms directly from precomputed ``prepared`` data."""
    geom, items = prepared["geom"], prepared["items"]
    ax_t = fig.add_subplot(subspec)
    ax_t.axis("off")
    ax_t.set_facecolor("none")
    pad_kw = {"pad": float(panel_cfg["title_pad"])} if "title_pad" in panel_cfg else {}
    ax_t.set_title(str(panel_cfg["title"]), loc="left", **pad_kw).set_x(title_x)

    n_cols = len(items)
    last_scale = float(panel_cfg.get("last_col_scale", 1.12))
    widths = [1.0] * (n_cols - 1) + [last_scale]
    hdr_r = float(panel_cfg.get("header_height_ratio", 0.285))
    gs = gridspec.GridSpecFromSubplotSpec(
        2,
        n_cols,
        subplot_spec=subspec,
        height_ratios=[hdr_r, 1.0 - hdr_r],
        width_ratios=widths,
        hspace=float(panel_cfg.get("header_hspace", 0.06)),
        wspace=float(panel_cfg.get("col_wspace", 0.16)),
    )
    for idx, (spec, dist, p_pos, p_neg) in enumerate(items):
        _draw_header(fig.add_subplot(gs[0, idx]), spec, dist, panel_cfg)
        _draw_bars(
            fig.add_subplot(gs[1, idx]), spec, dist, p_pos, p_neg, geom, idx, n_cols, panel_cfg
        )
