"""Horizontal difference and cross-drug transfer forest panels for medication figures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec

from eeg_adhd_epilepsy.viz.decoding_style import (
    COL_CHARCOAL,
    COL_DIVIDER,
    COL_SLATE,
    INK,
    INK_SEC,
    MM_PER_INCH,
    SURFACE,
    font_pt,
    resolve_color,
)

__all__ = ["draw_difference_forest_panel", "draw_transfer_forest_panel"]

_CTR: dict[str, Any] = {"ha": "center", "va": "center"}
_LBL: dict[str, Any] = {"color": INK, "ha": "right", "va": "center", "clip_on": False}
_DOT: dict[str, Any] = {"marker": "o", "ls": "None", "ms": 3.6, "mec": SURFACE, "mew": 0.35}
_DMD: dict[str, Any] = {"marker": "D", "ls": "None", "ms": 3.0, "mfc": SURFACE, "mec": INK}
_LEG: dict[str, Any] = {
    "loc": "upper left",
    "bbox_to_anchor": (0.0, 1.00),
    "ncol": 1,
    "frameon": False,
    "handlelength": 1.05,
    "handletextpad": 0.38,
    "labelspacing": 0.22,
    "borderpad": 0.0,
    "borderaxespad": 0.0,
    "labelcolor": INK_SEC,
}


def _blank_ax(fig: Figure, spec: SubplotSpec, ylim: tuple[float, float] = (0.0, 1.0)) -> Axes:
    ax = fig.add_subplot(spec)
    ax.set(xlim=(0.0, 1.0), ylim=ylim, xticks=[], yticks=[])
    ax.axis("off")
    return ax


def _col_header(ax: Axes, text: str) -> None:
    ax.annotate(
        text,
        xy=(0.50, 1.0),
        xycoords="axes fraction",
        xytext=(0.0, 2.2),
        textcoords="offset points",
        fontsize=font_pt("base"),
        fontweight="bold",
        color=INK_SEC,
        ha="center",
        va="bottom",
        annotation_clip=False,
    )


def _draw_whisker(
    ax: Axes, y: float, lo: float, hi: float, med: float, lcol: str, dcol: str, alpha: float
) -> None:
    ax.plot([lo, hi], [y, y], color=lcol, lw=1.10, alpha=alpha, solid_capstyle="butt", zorder=2.8)
    ax.plot(med, y, mfc=dcol, zorder=4.4, **_DOT)


def _style_axis(ax: Axes, ticks: Sequence[float], labels: Sequence[str], ref_x: float) -> None:
    ax.axvline(ref_x, color=COL_SLATE, ls="--", lw=0.65, zorder=1.0)
    ax.set_xticks(list(ticks))
    ax.set_xticklabels(list(labels), fontsize=font_pt("tick"), color=INK)
    ax.tick_params(axis="x", length=2.0, width=0.55, pad=1.5, colors=INK)
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.spines["bottom"].set_color(INK_SEC)


def _title_ax(fig: Figure, spec: SubplotSpec, text: str, y: float, **extra: Any) -> Axes:
    ax = _blank_ax(fig, spec)
    kw = {"fontsize": font_pt("title"), "fontweight": "bold", "color": INK, "ha": "left"}
    ax.text(0.0, y, text, va="top", clip_on=False, **kw, **extra)
    return ax


def draw_difference_forest_panel(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], norm_df: pd.DataFrame
) -> Axes:
    """Draw unmedicated-minus-medicated AUC difference forest panel with median column."""
    hdr_r = float(panel_cfg["header_ratio"])
    outer = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=subspec, height_ratios=[hdr_r, 1.0 - hdr_r], hspace=0.0
    )
    ax_t = _title_ax(fig, outer[0, 0], str(panel_cfg["title"]), 0.98, linespacing=1.15)
    if "subtitle" in panel_cfg:
        kw = {"fontsize": font_pt("base"), "color": INK_SEC, "ha": "left", "va": "top"}
        ax_t.text(
            0.0, float(panel_cfg["subtitle_y"]), str(panel_cfg["subtitle"]), clip_on=False, **kw
        )

    gs_b = gridspec.GridSpecFromSubplotSpec(
        1,
        3,
        subplot_spec=outer[1, 0],
        width_ratios=list(panel_cfg["col_width_ratios"]),
        wspace=float(panel_cfg["col_wspace"]),
    )
    row_w = [1.82 if "\n" in str(lbl) else 1.00 for lbl in norm_df["plot_label"].astype(str)]
    yc, cur = [], 0.0
    for i, w in enumerate(row_w):
        cur = 0.0 if i == 0 else cur - 0.5 * (row_w[i - 1] + w)
        yc.append(cur)
    ylim = (yc[-1] - 0.62 * row_w[-1], yc[0] + 0.56 * row_w[0])
    ax_lbl, ax_p, ax_med = (
        _blank_ax(fig, gs_b[0, 0], ylim),
        fig.add_subplot(gs_b[0, 1]),
        _blank_ax(fig, gs_b[0, 2], ylim),
    )
    _col_header(ax_med, str(panel_cfg["value_header"]))

    vals = [
        0.0,
        *norm_df["diff_unmed_minus_med_lo95"].astype(float),
        *norm_df["diff_unmed_minus_med_hi95"].astype(float),
    ]
    d_pad = max(0.022, 0.075 * (max(vals) - min(vals)))
    d_lo, d_hi = min(min(vals), -0.18) - d_pad, max(max(vals), 0.12) + d_pad
    step = 0.05 if (d_hi - d_lo) <= 0.25 else (0.10 if (d_hi - d_lo) <= 0.55 else 0.20)
    k0, k1 = int(np.ceil((d_lo + 1e-9) / step)), int(np.floor((d_hi - 1e-9) / step))
    ticks = [round(k * step, 4) for k in range(k0, k1 + 1)]
    ax_p.set(facecolor=SURFACE, xlim=(d_lo, d_hi), ylim=ylim)

    minus, n_rows = "\u2212", len(norm_df)
    lbl_fs, val_fs = font_pt("label"), font_pt("value")
    for i, (_, r) in enumerate(norm_df.iterrows()):
        yi = yc[i]
        if i < n_rows - 1:
            for ax_d in (ax_p, ax_med):
                ax_d.axhline(0.5 * (yc[i] + yc[i + 1]), color=COL_DIVIDER, lw=0.45, zorder=0.5)
        ax_lbl.text(0.98, yi, str(r["plot_label"]), fontsize=lbl_fs, linespacing=1.04, **_LBL)
        lo_v, hi_v, med_v = (
            float(r["diff_unmed_minus_med_lo95"]),
            float(r["diff_unmed_minus_med_hi95"]),
            float(r["diff_unmed_minus_med_median"]),
        )
        _draw_whisker(ax_p, yi, lo_v, hi_v, med_v, COL_SLATE, COL_CHARCOAL, 1.0)
        med_txt = "0.000" if abs(med_v) < 5e-4 else f"{minus if med_v < 0 else '+'}{abs(med_v):.3f}"
        ax_med.text(0.50, yi, med_txt, fontsize=val_fs, color=INK, **_CTR)

    t_lbls = ["0" if abs(t) < 1e-9 else f"{minus if t < 0 else '+'}{abs(t):.1f}" for t in ticks]
    _style_axis(ax_p, ticks, t_lbls, ref_x=0.0)
    ax_p.set_xlabel(str(panel_cfg["xlabel"]), fontsize=font_pt("base"), color=INK, labelpad=1.8)
    return ax_p


def draw_transfer_forest_panel(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], transfer_df: pd.DataFrame
) -> Axes:
    """Draw dual-track cross-drug transfer forest panel with transfer and own-test columns."""
    outer = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=subspec, height_ratios=list(panel_cfg["height_ratios"]), hspace=0.0
    )
    _title_ax(fig, outer[0, 0], str(panel_cfg["title"]), 0.96)

    tracks = list(panel_cfg["tracks"])
    ax_leg = _blank_ax(fig, outer[1, 0])
    h_leg = [
        mlines.Line2D(
            [],
            [],
            marker="o",
            ls="-",
            lw=1.10,
            ms=3.4,
            color=resolve_color(str(tr["color"])),
            mfc=resolve_color(str(tr["color"])),
            mec=SURFACE,
            mew=0.35,
            label=str(tr["legend_label"]),
        )
        for tr in tracks
    ] + [
        mlines.Line2D(
            [],
            [],
            marker="D",
            ls="None",
            ms=2.9,
            mfc=SURFACE,
            mec=INK,
            mew=0.90,
            label=str(panel_cfg["own_legend_label"]),
        )
    ]
    ax_leg.legend(handles=h_leg, fontsize=font_pt("legend"), **_LEG)

    gs_b = gridspec.GridSpecFromSubplotSpec(
        1,
        4,
        subplot_spec=outer[2, 0],
        width_ratios=list(panel_cfg["col_width_ratios"]),
        wspace=float(panel_cfg["col_wspace"]),
    )
    scheme_order = list(dict.fromkeys(transfer_df["scheme_key"].astype(str)))
    lbl_by_sid = dict(
        zip(transfer_df["scheme_key"].astype(str), transfer_df["plot_label"].astype(str))
    )
    idx_c = {(str(r["scheme_key"]), str(r["series_id"])): r for _, r in transfer_df.iterrows()}
    n_rows = len(scheme_order)
    ylim = (-0.50, float(n_rows) - 0.50)
    body_h_mm = (
        float(outer[2, 0].get_position(fig).height) * float(fig.get_figheight()) * MM_PER_INCH
    )
    dy_track = (float(panel_cfg["track_pitch_mm"]) / 2.0) / max(1e-6, body_h_mm / float(n_rows))

    ax_lbl, ax_p = _blank_ax(fig, gs_b[0, 0], ylim), fig.add_subplot(gs_b[0, 1])
    ax_tr, ax_own = _blank_ax(fig, gs_b[0, 2], ylim), _blank_ax(fig, gs_b[0, 3], ylim)
    _col_header(ax_tr, str(panel_cfg["transfer_header"]))
    _col_header(ax_own, str(panel_cfg["own_header"]))

    ax_p.set(facecolor=SURFACE, xlim=tuple(float(v) for v in panel_cfg["xlim"]), ylim=ylim)
    lbl_fs, val_fs = font_pt("label"), font_pt("value")
    for i, sid in enumerate(scheme_order):
        yi = float(n_rows - 1 - i)
        if i < n_rows - 1:
            for ax_d in (ax_p, ax_tr, ax_own):
                ax_d.axhline(yi - 0.50, color=COL_DIVIDER, lw=0.45, zorder=0.5)
        ax_lbl.text(0.96, yi, lbl_by_sid[sid], fontsize=lbl_fs, linespacing=1.02, **_LBL)
        for t_idx, tr in enumerate(tracks):
            y_t = yi + (dy_track if t_idx == 0 else -dy_track)
            col = resolve_color(str(tr["color"]))
            r_tr, r_own = (
                idx_c[(sid, str(tr["transfer_series"]))],
                idx_c[(sid, str(tr["own_series"]))],
            )
            tr_m, own_m = float(r_tr["auc_median"]), float(r_own["auc_median"])
            _draw_whisker(
                ax_p, y_t, float(r_tr["auc_95_lo"]), float(r_tr["auc_95_hi"]), tr_m, col, col, 0.85
            )
            ax_p.plot(own_m, y_t, mew=0.85, zorder=4.7, **_DMD)
            ax_tr.text(0.50, y_t, f"{tr_m:.3f}", fontsize=val_fs, color=col, **_CTR)
            ax_own.text(0.50, y_t, f"{own_m:.3f}", fontsize=val_fs, color=INK_SEC, **_CTR)

    xticks = [float(v) for v in panel_cfg["xticks"]]
    _style_axis(ax_p, xticks, [f"{v:.2f}" for v in xticks], ref_x=0.50)
    ch_kw = {"xycoords": ("data", "axes fraction"), "textcoords": "offset points", "color": INK_SEC}
    ax_p.annotate(
        str(panel_cfg["chance_label"]),
        xy=(0.50, 0.0),
        xytext=(0.0, float(panel_cfg["chance_y_offset"])),
        fontsize=font_pt("base"),
        ha="center",
        va="top",
        annotation_clip=False,
        **ch_kw,
    )
    ax_p.set_xlabel(
        str(panel_cfg["xlabel"]),
        fontsize=font_pt("base"),
        color=INK,
        labelpad=1.8,
        x=float(panel_cfg["xlabel_x"]),
    )
    return ax_p
