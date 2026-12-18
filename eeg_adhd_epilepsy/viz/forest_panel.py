"""Horizontal difference and cross-drug transfer forest panels for medication decoding figures."""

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


def _style_forest_axis(ax: Axes, ticks: Sequence[float], tick_labels: Sequence[str]) -> None:
    ax.set_xticks(list(ticks))
    ax.set_xticklabels(list(tick_labels), fontsize=font_pt("tick"), color=INK)
    ax.tick_params(axis="x", length=2.0, width=0.55, pad=1.5, colors=INK)
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.spines["bottom"].set_color(INK_SEC)


def draw_difference_forest_panel(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], norm_df: pd.DataFrame
) -> Axes:
    """Draw unmedicated-minus-medicated AUC difference forest panel with median value column."""
    hdr_r = float(panel_cfg.get("header_ratio", 0.347))
    outer = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=subspec, height_ratios=[hdr_r, 1.0 - hdr_r], hspace=0.0
    )
    ax_t = fig.add_subplot(outer[0, 0])
    ax_t.axis("off")
    ax_t.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=[], yticks=[])
    ax_t.text(
        0.0,
        0.98,
        str(panel_cfg["title"]),
        fontsize=font_pt("title"),
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
        linespacing=1.15,
        clip_on=False,
    )
    if panel_cfg.get("subtitle"):
        ax_t.text(
            0.0,
            float(panel_cfg.get("subtitle_y", 0.34)),
            str(panel_cfg["subtitle"]),
            fontsize=font_pt("base"),
            color=INK_SEC,
            ha="left",
            va="top",
            clip_on=False,
        )

    gs_body = gridspec.GridSpecFromSubplotSpec(
        1,
        3,
        subplot_spec=outer[1, 0],
        width_ratios=list(panel_cfg.get("col_width_ratios", (30.0, 35.5, 13.1))),
        wspace=float(panel_cfg.get("col_wspace", 0.04)),
    )
    ax_lbl, ax_p, ax_med = (fig.add_subplot(gs_body[0, i]) for i in range(3))

    row_w = [1.82 if "\n" in str(lbl) else 1.00 for lbl in norm_df["plot_label"].astype(str)]
    yc: list[float] = []
    cur = 0.0
    for i, w in enumerate(row_w):
        cur = 0.0 if i == 0 else cur - 0.5 * (row_w[i - 1] + w)
        yc.append(cur)
    y_top, y_bot = yc[0] + 0.56 * row_w[0], yc[-1] - 0.62 * row_w[-1]
    for ax_x in (ax_lbl, ax_med):
        ax_x.set(xlim=(0.0, 1.0), ylim=(y_bot, y_top), xticks=[], yticks=[])
        ax_x.axis("off")

    diff_vals = [
        0.0,
        *norm_df["diff_unmed_minus_med_lo95"].astype(float),
        *norm_df["diff_unmed_minus_med_hi95"].astype(float),
    ]
    d_pad = max(0.022, 0.075 * (max(diff_vals) - min(diff_vals)))
    d_lo, d_hi = min(min(diff_vals), -0.18) - d_pad, max(max(diff_vals), 0.12) + d_pad
    span = d_hi - d_lo
    step = 0.05 if span <= 0.25 else (0.10 if span <= 0.55 else 0.20)
    d_ticks = [
        round(k * step, 4)
        for k in range(int(np.ceil((d_lo + 1e-9) / step)), int(np.floor((d_hi - 1e-9) / step)) + 1)
    ]

    ax_p.set(facecolor=SURFACE, xlim=(d_lo, d_hi), ylim=(y_bot, y_top))
    ax_p.axvline(0.0, color=COL_SLATE, ls="--", lw=0.65, zorder=1.0)
    ax_med.annotate(
        str(panel_cfg.get("value_header", "Median")),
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

    n_rows = len(norm_df)
    for i, (_, r) in enumerate(norm_df.iterrows()):
        yi = yc[i]
        if i < n_rows - 1:
            yd = 0.5 * (yc[i] + yc[i + 1])
            for ax_d in (ax_p, ax_med):
                ax_d.axhline(yd, color=COL_DIVIDER, lw=0.45, zorder=0.5)
        ax_lbl.text(
            0.98,
            yi,
            str(r["plot_label"]),
            fontsize=font_pt("label"),
            color=INK,
            ha="right",
            va="center",
            linespacing=1.04,
            clip_on=False,
        )
        lo_v, hi_v, med_v = (
            float(r["diff_unmed_minus_med_lo95"]),
            float(r["diff_unmed_minus_med_hi95"]),
            float(r["diff_unmed_minus_med_median"]),
        )
        ax_p.plot(
            [lo_v, hi_v], [yi, yi], color=COL_SLATE, lw=1.10, solid_capstyle="butt", zorder=2.8
        )
        ax_p.plot(
            med_v,
            yi,
            marker="o",
            ls="None",
            ms=3.6,
            mfc=COL_CHARCOAL,
            mec=SURFACE,
            mew=0.35,
            zorder=4.2,
        )
        minus = "\u2212"
        med_txt = "0.000" if abs(med_v) < 5e-4 else f"{minus if med_v < 0 else '+'}{abs(med_v):.3f}"
        ax_med.text(
            0.50, yi, med_txt, fontsize=font_pt("value"), color=INK, ha="center", va="center"
        )

    t_lbls = ["0" if abs(t) < 1e-9 else f"{minus if t < 0 else '+'}{abs(t):.1f}" for t in d_ticks]
    _style_forest_axis(ax_p, d_ticks, t_lbls)
    ax_p.set_xlabel(
        str(panel_cfg.get("xlabel", "AUC difference (unmedicated \u2212 medicated)")),
        fontsize=font_pt("base"),
        color=INK,
        labelpad=1.8,
    )
    return ax_p


def draw_transfer_forest_panel(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], transfer_df: pd.DataFrame
) -> Axes:
    """Draw dual-track cross-drug transfer forest panel with transfer and own-test value columns."""
    h_ratios = list(panel_cfg.get("height_ratios", (4.6, 14.6, 58.9)))
    outer = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=subspec, height_ratios=h_ratios, hspace=0.0
    )
    ax_t = fig.add_subplot(outer[0, 0])
    ax_t.axis("off")
    ax_t.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=[], yticks=[])
    ax_t.text(
        0.0,
        0.96,
        str(panel_cfg["title"]),
        fontsize=font_pt("title"),
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
        clip_on=False,
    )

    tracks = list(panel_cfg["tracks"])
    ax_leg = fig.add_subplot(outer[1, 0])
    ax_leg.axis("off")
    ax_leg.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=[], yticks=[])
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
    ]
    h_leg.append(
        mlines.Line2D(
            [],
            [],
            marker="D",
            ls="None",
            ms=2.9,
            mfc=SURFACE,
            mec=INK,
            mew=0.90,
            label=str(
                panel_cfg.get("own_legend_label", "Same model, new children of its own drug")
            ),
        )
    )
    ax_leg.legend(
        handles=h_leg,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.00),
        ncol=1,
        frameon=False,
        fontsize=font_pt("legend"),
        handlelength=1.05,
        handletextpad=0.38,
        labelspacing=0.22,
        borderpad=0.0,
        borderaxespad=0.0,
        labelcolor=INK_SEC,
    )

    gs_body = gridspec.GridSpecFromSubplotSpec(
        1,
        4,
        subplot_spec=outer[2, 0],
        width_ratios=list(panel_cfg.get("col_width_ratios", (27.5, 29.0, 11.2, 10.8))),
        wspace=float(panel_cfg.get("col_wspace", 0.04)),
    )
    ax_lbl, ax_p, ax_tr, ax_own = (fig.add_subplot(gs_body[0, i]) for i in range(4))

    scheme_order = list(dict.fromkeys(transfer_df["scheme_key"].astype(str)))
    lbl_by_sid = (
        transfer_df.drop_duplicates("scheme_key")
        .set_index("scheme_key")["plot_label"]
        .astype(str)
        .to_dict()
    )
    idx_c = {(str(r["scheme_key"]), str(r["series_id"])): r for _, r in transfer_df.iterrows()}
    n_rows = len(scheme_order)
    yc = [float(n_rows - 1 - i) for i in range(n_rows)]
    y_top, y_bot = float(n_rows) - 0.50, -0.50
    body_h_mm = (
        float(outer[2, 0].get_position(fig).height) * float(fig.get_figheight()) * MM_PER_INCH
    )
    pitch_mm = float(panel_cfg.get("track_pitch_mm", 2.666))
    dy_track = (pitch_mm / 2.0) / max(1e-6, body_h_mm / (y_top - y_bot))

    for ax_x in (ax_lbl, ax_tr, ax_own):
        ax_x.set(xlim=(0.0, 1.0), ylim=(y_bot, y_top), xticks=[], yticks=[])
        ax_x.axis("off")

    xlim = tuple(float(v) for v in panel_cfg.get("xlim", (0.485, 0.662)))
    ax_p.set(facecolor=SURFACE, xlim=xlim, ylim=(y_bot, y_top))
    ax_p.axvline(0.50, color=COL_SLATE, ls="--", lw=0.65, zorder=1.0)
    for ax_h, h_txt in (
        (ax_tr, str(panel_cfg.get("transfer_header", "Transfer"))),
        (ax_own, str(panel_cfg.get("own_header", "Own test"))),
    ):
        ax_h.annotate(
            h_txt,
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

    for i, sid in enumerate(scheme_order):
        yi = yc[i]
        if i < n_rows - 1:
            for ax_d in (ax_p, ax_tr, ax_own):
                ax_d.axhline(yi - 0.50, color=COL_DIVIDER, lw=0.45, zorder=0.5)
        ax_lbl.text(
            0.96,
            yi,
            lbl_by_sid[sid],
            fontsize=font_pt("label"),
            color=INK,
            ha="right",
            va="center",
            linespacing=1.02,
            clip_on=False,
        )
        for t_idx, tr in enumerate(tracks):
            y_t = yi + (dy_track if t_idx == 0 else -dy_track)
            col = resolve_color(str(tr["color"]))
            r_tr = idx_c[(sid, str(tr["transfer_series"]))]
            r_own = idx_c[(sid, str(tr["own_series"]))]
            ax_p.plot(
                [float(r_tr["auc_95_lo"]), float(r_tr["auc_95_hi"])],
                [y_t, y_t],
                color=col,
                lw=1.10,
                alpha=0.85,
                solid_capstyle="butt",
                zorder=2.8,
            )
            ax_p.plot(
                float(r_tr["auc_median"]),
                y_t,
                marker="o",
                ls="None",
                ms=3.6,
                mfc=col,
                mec=SURFACE,
                mew=0.35,
                zorder=4.4,
            )
            ax_p.plot(
                float(r_own["auc_median"]),
                y_t,
                marker="D",
                ls="None",
                ms=3.0,
                mfc=SURFACE,
                mec=INK,
                mew=0.85,
                zorder=4.7,
            )
            ax_tr.text(
                0.50,
                y_t,
                f"{float(r_tr['auc_median']):.3f}",
                fontsize=font_pt("value"),
                color=col,
                ha="center",
                va="center",
            )
            ax_own.text(
                0.50,
                y_t,
                f"{float(r_own['auc_median']):.3f}",
                fontsize=font_pt("value"),
                color=INK_SEC,
                ha="center",
                va="center",
            )

    xticks = [float(v) for v in panel_cfg.get("xticks", (0.50, 0.55, 0.60, 0.65))]
    _style_forest_axis(ax_p, xticks, [f"{v:.2f}" for v in xticks])
    ax_p.annotate(
        str(panel_cfg.get("chance_label", "Chance")),
        xy=(0.50, 0.0),
        xycoords=("data", "axes fraction"),
        xytext=(0.0, float(panel_cfg.get("chance_y_offset", -13.2))),
        textcoords="offset points",
        fontsize=font_pt("base"),
        color=INK_SEC,
        ha="center",
        va="top",
        annotation_clip=False,
    )
    ax_p.set_xlabel(
        str(panel_cfg.get("xlabel", "AUC per child")),
        fontsize=font_pt("base"),
        color=INK,
        labelpad=1.8,
        x=float(panel_cfg.get("xlabel_x", 0.62)),
    )
    return ax_p
