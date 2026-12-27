"""Mirrored per-child model score histograms reading precomputed bin percentages."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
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
    *,
    xlim: tuple[float, float],
    centers: np.ndarray,
    bw: float,
    y_half: float,
    xticks: Sequence[float],
    yticks: Sequence[int],
    idx: int,
    n_cols: int,
    panel_cfg: Mapping[str, Any],
) -> None:
    above = bool(dist["above_chance"])
    ax.set(xlim=xlim, ylim=(-y_half, y_half))
    pos_fc = resolve_color(str(spec["color"])) if above else COL_MID_GREY
    ax.bar(
        centers,
        p_pos,
        width=bw * 0.90,
        color=pos_fc,
        edgecolor=INK if above else COL_SLATE,
        lw=0.30,
        zorder=2.5,
    )
    ax.bar(
        centers,
        -p_neg,
        width=bw * 0.90,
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
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{v:.1f}" for v in xticks], color=INK_SEC)
    ax.tick_params(axis="x", length=1.8, width=0.5, pad=1.4)
    if idx == 0:
        ax.set_yticks(yticks)
        ax.set_yticklabels([str(abs(v)) for v in yticks], color=INK)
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
    histograms: Mapping[str, Mapping[str, Any]],
    bins: np.ndarray,
    percentages: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    title_x: float = 0.0,
) -> None:
    """Draw mirrored per-child score histograms from precomputed bin edges and percentages."""
    lo_x, hi_x = float(bins[0]), float(bins[-1])
    bw = float(bins[1] - bins[0])
    centers = 0.5 * (bins[:-1] + bins[1:])
    max_p = max(max(float(p.max()), float(n.max())) for p, n in percentages.values())
    y_half = max(12.0, max_p * 1.15)
    step = 10 if y_half <= 28 else (15 if y_half <= 42 else 20)
    top_t = max(step, int(math.floor((max_p * 1.02) / step) * step))
    yticks = [-top_t, 0, top_t]
    t_lo, t_hi = round(lo_x + 0.1 * (hi_x - lo_x), 1), round(hi_x - 0.1 * (hi_x - lo_x), 1)
    xticks = sorted({t_lo, round(0.5 * (t_lo + t_hi), 1), t_hi})

    ax_t = fig.add_subplot(subspec)
    ax_t.axis("off")
    ax_t.set_facecolor("none")
    pad_kw = {"pad": float(panel_cfg["title_pad"])} if "title_pad" in panel_cfg else {}
    ax_t.set_title(str(panel_cfg["title"]), loc="left", **pad_kw).set_x(title_x)

    groups = panel_cfg["groups"]
    n_cols = len(groups)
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
    for idx, spec in enumerate(groups):
        gkey = str(spec["group_key"])
        dist = histograms[gkey]
        p_pos, p_neg = percentages[gkey]
        _draw_header(fig.add_subplot(gs[0, idx]), spec, dist, panel_cfg)
        _draw_bars(
            fig.add_subplot(gs[1, idx]),
            spec,
            dist,
            p_pos,
            p_neg,
            xlim=(lo_x, hi_x),
            centers=centers,
            bw=bw,
            y_half=y_half,
            xticks=xticks,
            yticks=yticks,
            idx=idx,
            n_cols=n_cols,
            panel_cfg=panel_cfg,
        )
