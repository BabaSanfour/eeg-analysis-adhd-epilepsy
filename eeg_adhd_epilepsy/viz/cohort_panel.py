"""Cohort composition panel (sex, age group, comorbidities, and overlap UpSet)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.gridspec import SubplotSpec
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator

from eeg_adhd_epilepsy.viz.decoding_style import (
    COL_ADHD,
    COL_CHARCOAL,
    COL_DIVIDER,
    COL_GREY,
    COL_LIGHT_GREY,
    COL_PALE_GREY,
    COL_PALE_SLATE,
    COL_SLATE,
    INK,
    INK_SEC,
    SURFACE,
    resolve_color,
)

__all__ = ["draw_cohort_panel"]

_LEFT: dict[str, Any] = {"ha": "left", "va": "center", "clip_on": False}
_RIGHT: dict[str, Any] = {"ha": "right", "va": "center", "clip_on": False}
_CENTER: dict[str, Any] = {"ha": "center", "va": "center", "clip_on": False}


def _measure_text_pt(text: str, fontsize: float = 6.0, fontweight: str = "normal") -> float:
    prop = FontProperties(family="sans-serif", weight=fontweight, size=fontsize)
    return float(TextPath((0.0, 0.0), text, prop=prop).get_extents().width)


def _draw_inline_key(
    ax: Axes,
    bounds: tuple[float, float, float],
    header: str,
    items: Sequence[tuple[str, str]],
    ax_size_pt: tuple[float, float],
) -> None:
    x0, x1, y_c = bounds
    ax_w_pt, ax_h_pt = ax_size_pt
    sw_w, sw_h = 4.2, 4.0 / ax_h_pt
    hdr_w = _measure_text_pt(header, 6.0, "bold") * 1.03
    widths = [_measure_text_pt(lbl) * 1.03 for lbl, _ in items]
    gap_h, gap_s, gap_i = 4.0, 1.6, 3.6
    needed = hdr_w + gap_h + sum(sw_w + gap_s + w for w in widths) + gap_i * max(0, len(items) - 1)
    avail = (x1 - x0) * ax_w_pt
    if needed > avail > 0:
        shrink = min(1.8, (needed - avail) / max(1, len(items)))
        gap_h, gap_i = max(2.2, gap_h - shrink), max(2.0, gap_i - shrink)
    cur_x = x0
    ax.text(cur_x, y_c, header, fontweight="bold", color=INK, **_LEFT)
    cur_x += (hdr_w + gap_h) / ax_w_pt
    for idx, ((lbl, col), w_pt) in enumerate(zip(items, widths, strict=True)):
        ax.barh(
            y_c, sw_w / ax_w_pt, left=cur_x, height=sw_h, color=col, edgecolor="none", clip_on=False
        )
        cur_x += (sw_w + gap_s) / ax_w_pt
        ax.text(cur_x, y_c, lbl, color=INK_SEC, **_LEFT)
        cur_x += w_pt / ax_w_pt + (gap_i / ax_w_pt if idx < len(items) - 1 else 0.0)


def _draw_stacked_bar_row(
    ax: Axes,
    bounds: tuple[float, float, float, float],
    segments: Sequence[tuple[int, str, str]],
    ax_w_pt: float,
) -> None:
    x0, x1, y_c, bar_h = bounds
    total = sum(cnt for cnt, _, _ in segments)
    if total <= 0:
        return
    cur_x, y0 = x0, y_c - bar_h * 0.5
    for idx, (cnt, fcol, tcol) in enumerate(segments):
        seg_w = (x1 - x0) * (cnt / total)
        if seg_w <= 0:
            continue
        ax.barh(
            y_c,
            seg_w,
            left=cur_x,
            height=bar_h,
            color=fcol,
            edgecolor="none",
            clip_on=False,
            zorder=3,
        )
        if idx > 0:
            ax.plot([cur_x, cur_x], [y0, y0 + bar_h], color=SURFACE, lw=0.65, zorder=4)
        if _measure_text_pt(str(cnt)) + 1.4 <= seg_w * ax_w_pt:
            ax.text(cur_x + seg_w * 0.5, y_c, str(cnt), color=tcol, zorder=4.5, **_CENTER)
        cur_x += seg_w


def _draw_covariate_bars(ax_cov: Axes, fig: Figure, panel_data: Mapping[str, Any]) -> None:
    ax_cov.axis("off")
    ax_cov.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    pos = ax_cov.get_position()
    ax_w_pt = max(1.0, pos.width * fig.get_figwidth() * 72.0)
    ax_h_pt = max(1.0, pos.height * fig.get_figheight() * 72.0)
    for y_val, lbl in ((0.51, "ADHD"), (0.16, "Non-ADHD")):
        ax_cov.text(0.0, y_val, lbl, color=INK, **_LEFT)
    x_sex0 = max(
        0.155, (max(_measure_text_pt("ADHD"), _measure_text_pt("Non-ADHD")) + 4.5) / ax_w_pt
    )
    _draw_inline_key(
        ax_cov,
        (x_sex0, 0.492, 0.88),
        "Sex",
        [("Girls", COL_SLATE), ("Boys", COL_PALE_SLATE)],
        (ax_w_pt, ax_h_pt),
    )
    _draw_inline_key(
        ax_cov,
        (0.525, 1.0, 0.88),
        "Age (yr)",
        [("5\u20138", COL_PALE_GREY), ("9\u201312", COL_LIGHT_GREY), ("13\u201318", COL_CHARCOAL)],
        (ax_w_pt, ax_h_pt),
    )
    for y_val, cov in ((0.51, panel_data["adhd"]), (0.16, panel_data["non_adhd"])):
        _draw_stacked_bar_row(
            ax_cov,
            (x_sex0, 0.492, y_val, 0.27),
            [(int(cov["n_female"]), COL_SLATE, SURFACE), (int(cov["n_male"]), COL_PALE_SLATE, INK)],
            ax_w_pt,
        )
        _draw_stacked_bar_row(
            ax_cov,
            (0.525, 1.0, y_val, 0.27),
            [
                (int(cov["n_age_5_8"]), COL_PALE_GREY, INK),
                (int(cov["n_age_9_12"]), COL_LIGHT_GREY, INK),
                (int(cov["n_age_13_18"]), COL_CHARCOAL, SURFACE),
            ],
            ax_w_pt,
        )


def _draw_upset_top(
    ax_tl: Axes, ax_bars: Axes, bars: Sequence[Mapping[str, Any]], x_base: float
) -> tuple[float, float]:
    ax_tl.axis("off")
    ax_tl.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    for y_sw, fcol, ecol, lw, hatch, lbl, tcol in (
        (0.82, COL_ADHD, "none", 0.0, None, "ADHD", INK),
        (0.58, COL_GREY, "none", 0.0, None, "Non-ADHD", INK),
        (0.32, COL_GREY, COL_CHARCOAL, 0.55, "///", "Drug-resistant", INK_SEC),
    ):
        rect = mpatches.Rectangle(
            (0.0, y_sw), 0.068, 0.145, fc=fcol, ec=ecol, lw=lw, hatch=hatch, clip_on=False
        )
        ax_tl.add_patch(rect)
        ax_tl.text(0.10, y_sw + 0.070, lbl, color=tcol, **_LEFT)
    ax_tl.text(x_base, 0.01, "Total", color=INK_SEC, ha="right", va="bottom")

    xlim = (-0.65, len(bars) - 0.30)
    max_bar = max((int(b["count"]) for b in bars), default=1)
    for idx, bar in enumerate(bars):
        is_other = bar["kind"] == "other"
        bar_col = COL_SLATE if is_other else (COL_ADHD if bar["is_adhd"] else COL_GREY)
        txt_col = COL_ADHD if (not is_other and bar["is_adhd"]) else COL_SLATE
        ax_bars.bar(idx, bar["count"], width=0.62, color=bar_col, zorder=3)
        ax_bars.text(
            idx,
            bar["count"] + max_bar * 0.028,
            str(bar["count"]),
            color=txt_col,
            ha="center",
            va="bottom",
            clip_on=False,
        )
    yticks = [
        int(t)
        for t in MaxNLocator(nbins=3, integer=True).tick_values(0, max_bar)
        if 0 <= t <= max_bar
    ]
    ax_bars.set(xlim=xlim, ylim=(0.0, max_bar * 1.26), xticks=[], yticks=yticks)
    ax_bars.set_yticklabels([str(t) for t in yticks], color=INK_SEC)
    ax_bars.spines["left"].set_bounds(0, yticks[-1])
    ax_bars.tick_params(axis="y", pad=1.8, colors=INK_SEC)
    ax_bars.set_ylabel("Children", fontsize=6.0, color=INK_SEC, labelpad=1.5)
    return xlim


def _draw_epilepsy_split_bar(
    ax_sets: Axes,
    r_i: int,
    bleft: float,
    blen: float,
    x_base: float,
    epi_split: tuple[int, int],
    ax_w_pt: float,
) -> None:
    n_res, n_nonres = epi_split
    w_res = blen * (n_res / max(1, n_res + n_nonres))
    rect = mpatches.Rectangle(
        (bleft, r_i - 0.30),
        w_res,
        0.60,
        fc=COL_GREY,
        ec=COL_CHARCOAL,
        lw=0.55,
        hatch="///",
        zorder=3.2,
    )
    ax_sets.add_patch(rect)
    ax_sets.barh(
        r_i,
        blen - w_res,
        left=bleft + w_res,
        height=0.60,
        color=COL_PALE_SLATE,
        edgecolor="none",
        zorder=3.0,
    )
    ax_sets.plot(
        [bleft + w_res, bleft + w_res],
        [r_i - 0.30, r_i + 0.30],
        color=COL_CHARCOAL,
        lw=0.55,
        zorder=3.6,
    )
    w_txt = (_measure_text_pt(str(n_res), 6.0, "bold") * 1.04) / ax_w_pt
    ax_sets.text(x_base + 0.02, r_i, str(n_res), fontweight="bold", color=COL_CHARCOAL, **_LEFT)
    ax_sets.text(x_base + 0.02 + w_txt, r_i, f"+{n_nonres}", color=INK_SEC, **_LEFT)


def _draw_upset_sets(
    ax_sets: Axes,
    fig: Figure,
    set_defs: Sequence[Mapping[str, Any]],
    set_totals: Sequence[int],
    epi_split: tuple[int, int],
    x_base: float,
) -> None:
    n_rows, max_span = len(set_defs), 0.215
    max_tot = max(set_totals) if set_totals else 1
    ax_sets.axis("off")
    ax_sets.set(xlim=(0.0, 1.0), ylim=(n_rows + 0.22, -0.45))
    ax_w_pt = max(1.0, ax_sets.get_position().width * fig.get_figwidth() * 72.0)

    for r_i, (sdef, tot) in enumerate(zip(set_defs, set_totals, strict=True)):
        blen = max_span * (tot / max_tot)
        bleft = x_base - blen
        if sdef["key"] == "epilepsy" and tot > 0:
            _draw_epilepsy_split_bar(ax_sets, r_i, bleft, blen, x_base, epi_split, ax_w_pt)
        else:
            ax_sets.barh(
                r_i,
                blen,
                left=bleft,
                height=0.60,
                color=resolve_color(str(sdef["color"])),
                edgecolor="none",
                zorder=3,
            )
        ax_sets.text(bleft - 0.016, r_i, str(tot), color=INK_SEC, **_RIGHT)
        ax_sets.text(0.968, r_i, str(sdef["label"]), color=INK, ha="right", va="center")
    ax_sets.plot([x_base, x_base], [-0.42, n_rows - 0.55], color=INK_SEC, lw=0.55, zorder=4)


def _draw_upset_matrix(
    ax_sets: Axes,
    ax_mat: Axes,
    bars: Sequence[Mapping[str, Any]],
    set_defs: Sequence[Mapping[str, Any]],
    xlim: tuple[float, float],
    dividers: Sequence[float],
) -> None:
    n_rows = len(set_defs)
    ax_mat.axis("off")
    ax_mat.set(xlim=xlim, ylim=(n_rows + 0.22, -0.45))
    for y_div in dividers:
        if y_div < n_rows - 0.5:
            ax_sets.axhline(y_div, color=COL_DIVIDER, lw=0.45, zorder=1.5)
            ax_mat.axhline(y_div, color=COL_DIVIDER, lw=0.45, zorder=1.5)
    for c_i, bar in enumerate(bars):
        if bar["kind"] == "other":
            ax_mat.plot([c_i, c_i], [0.0, n_rows - 1.0], color=COL_PALE_GREY, lw=0.70, ls=":")
            for r in range(n_rows):
                ax_mat.plot(
                    [c_i - 0.19, c_i + 0.19],
                    [r, r],
                    color=COL_GREY,
                    lw=1.05,
                    solid_capstyle="round",
                    zorder=3.2,
                )
            ax_mat.text(
                c_i + 0.24,
                n_rows - 0.38,
                "Other",
                color=COL_SLATE,
                ha="right",
                va="top",
                clip_on=False,
            )
            continue
        active = bar["active_rows"]
        inactive = [r for r in range(n_rows) if r not in set(active)]
        if inactive:
            ax_mat.scatter(
                [c_i] * len(inactive),
                inactive,
                s=7.5,
                color=COL_DIVIDER,
                edgecolors="none",
                zorder=2,
            )
        if len(active) >= 2:
            line_col = COL_ADHD if bar["is_adhd"] else COL_GREY
            ax_mat.plot(
                [c_i, c_i],
                [min(active), max(active)],
                color=line_col,
                lw=0.95,
                solid_capstyle="round",
                zorder=3,
            )
        for r in active:
            ax_mat.scatter(
                [c_i],
                [r],
                s=14.5,
                color=resolve_color(str(set_defs[r]["color"])),
                edgecolors=SURFACE,
                linewidths=0.35,
                zorder=4,
            )


def draw_cohort_panel(fig: Figure, subspec: SubplotSpec, panel_data: Mapping[str, Any]) -> None:
    """Draw the cohort covariate and UpSet overview panel from precomputed ``panel_data``."""
    gs_outer = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=subspec, height_ratios=[0.064, 0.196, 0.740], hspace=0.055
    )
    ax_hdr = fig.add_subplot(gs_outer[0, 0])
    ax_hdr.axis("off")
    ax_hdr.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    ax_hdr.set_title(str(panel_data["title"]))
    if panel_data.get("subtitle"):
        ax_hdr.text(
            0.0,
            0.88,
            str(panel_data["subtitle"]),
            fontsize=6.2,
            fontweight="bold",
            color=INK,
            ha="left",
            va="top",
            clip_on=False,
        )
    _draw_covariate_bars(fig.add_subplot(gs_outer[1, 0]), fig, panel_data)

    gs_upset = gridspec.GridSpecFromSubplotSpec(
        2,
        2,
        subplot_spec=gs_outer[2, 0],
        height_ratios=[0.74, 1.30],
        width_ratios=[1.05, 1.53],
        hspace=0.05,
        wspace=0.0,
    )
    x_base = 0.375
    ax_tl, ax_bars = fig.add_subplot(gs_upset[0, 0]), fig.add_subplot(gs_upset[0, 1])
    ax_sets, ax_mat = fig.add_subplot(gs_upset[1, 0]), fig.add_subplot(gs_upset[1, 1])
    xlim = _draw_upset_top(ax_tl, ax_bars, panel_data["bars"], x_base)
    _draw_upset_sets(
        ax_sets,
        fig,
        panel_data["set_defs"],
        panel_data["set_totals"],
        panel_data["epi_split"],
        x_base,
    )
    _draw_upset_matrix(
        ax_sets, ax_mat, panel_data["bars"], panel_data["set_defs"], xlim, panel_data["dividers"]
    )
