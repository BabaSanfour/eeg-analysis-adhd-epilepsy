"""Mirrored per-child model score histograms reading directly from ``histogram_data``."""

from __future__ import annotations

import math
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


def _draw_header(ax: Axes, spec: Mapping[str, Any], dist: Mapping[str, Any]) -> None:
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
        m_lbl = "matched" if dist["matched"] else "not matched"
        lines = [
            (0.90, grp[0], "bold", hcol),
            (0.65, f"{dist['scope_label']},", "normal", INK_SEC),
            (0.40, m_lbl, "normal", INK_SEC),
        ]
    flag = f"{round(float(dist['pct_adhd_flagged'])):d}% flagged" if above else "not above chance"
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
    xlabel: str,
    ylabel: str,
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
            ylabel,
            fontsize=font_pt("base"),
            color=INK,
            labelpad=2.2,
            linespacing=1.02,
        )
    else:
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
    if idx == n_cols // 2:
        ax.set_xlabel(xlabel, color=INK, labelpad=2.2)


def draw_child_histograms_panel(
    fig: Figure,
    subspec: SubplotSpec,
    panel_cfg: Mapping[str, Any],
    histograms: Mapping[str, Mapping[str, Any]],
    *,
    title_x: float = 0.0,
) -> None:
    """Draw mirrored per-child score histograms directly from ``histograms``."""
    groups = list(panel_cfg["groups"])
    splits = []
    for spec in groups:
        d = histograms[str(spec["group_key"])]
        y, sc = np.asarray(d["labels"], int), np.asarray(d["scores"], float)
        ok = np.isfinite(sc) & np.isin(y, [0, 1])
        splits.append((spec, d, sc[ok & (y == 1)], sc[ok & (y == 0)]))
    cat = np.concatenate([np.concatenate([sn, sp]) for _, _, sp, sn in splits])
    lo_x = float(np.floor(np.percentile(cat, 0.5) * 20.0) / 20.0)
    hi_x = float(np.ceil(np.percentile(cat, 99.5) * 20.0) / 20.0)
    bins = np.linspace(lo_x, hi_x, int(panel_cfg.get("n_bins", 12)) + 1)
    h_pos = [100.0 * np.histogram(sp, bins=bins)[0] / max(1, len(sp)) for _, _, sp, _ in splits]
    h_neg = [100.0 * np.histogram(sn, bins=bins)[0] / max(1, len(sn)) for _, _, _, sn in splits]
    max_p = max(max(float(p.max()), float(n.max())) for p, n in zip(h_pos, h_neg, strict=True))
    y_half = max(12.0, max_p * 1.15)
    step = 10 if y_half <= 28 else (15 if y_half <= 42 else 20)
    top_t = max(step, int(math.floor((max_p * 1.02) / step) * step))
    t_lo, t_hi = round(lo_x + 0.1 * (hi_x - lo_x), 1), round(hi_x - 0.1 * (hi_x - lo_x), 1)
    geom = {
        "lo_x": lo_x,
        "hi_x": hi_x,
        "bw": float(bins[1] - bins[0]),
        "centers": 0.5 * (bins[:-1] + bins[1:]),
        "y_half": y_half,
        "yticks": [-top_t, 0, top_t],
        "xticks": sorted({t_lo, round(0.5 * (t_lo + t_hi), 1), t_hi}),
    }

    ax_t = fig.add_subplot(subspec)
    ax_t.axis("off")
    ax_t.set_facecolor("none")
    pad_kw = {"pad": float(panel_cfg["title_pad"])} if "title_pad" in panel_cfg else {}
    ax_t.set_title(str(panel_cfg["title"]), loc="left", **pad_kw).set_x(title_x)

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
    xlabel = str(panel_cfg.get("xlabel", "Model score (towards ADHD \u2192)"))
    ylabel = str(panel_cfg.get("ylabel", "% of children\n(ADHD above,\nnon-ADHD below)"))
    for idx, ((spec, d, _, _), pp, pn) in enumerate(zip(splits, h_pos, h_neg, strict=True)):
        _draw_header(fig.add_subplot(gs[0, idx]), spec, d)
        _draw_bars(fig.add_subplot(gs[1, idx]), spec, d, pp, pn, geom, idx, n_cols, xlabel, ylabel)
