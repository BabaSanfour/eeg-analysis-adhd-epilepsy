"""Cohort composition panel (sex, age group, comorbidities, and overlap UpSet)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.gridspec import SubplotSpec
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator

from eeg_adhd_epilepsy.utils.artifacts import require_key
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
    font_pt,
    resolve_color,
)

__all__ = ["draw_cohort_panel"]

_LEFT: dict[str, Any] = {"ha": "left", "va": "center", "clip_on": False}
_RIGHT: dict[str, Any] = {"ha": "right", "va": "center", "clip_on": False}
_CENTER: dict[str, Any] = {"ha": "center", "va": "center", "clip_on": False}
_PRIMARY_MEDS = frozenset({"none", "methylphenidate", "lisdexamfetamine"})


def _text_pt(text: str, fontsize: float | None = None, weight: str = "normal") -> float:
    size = font_pt("base") if fontsize is None else fontsize
    prop = FontProperties(family="sans-serif", weight=weight, size=size)
    return float(TextPath((0.0, 0.0), text, prop=prop).get_extents().width)


def _set_mask(df: pd.DataFrame, key: str) -> pd.Series:
    if key in ("adhd", "non_adhd"):
        return df["adhd"] == (1 if key == "adhd" else 0)
    if key in ("epilepsy", "autism"):
        return df[key] == 1
    return df["adhd_med"] == key if key in _PRIMARY_MEDS else ~df["adhd_med"].isin(_PRIMARY_MEDS)


def _draw_inline_key(
    ax: Axes,
    bounds: tuple[float, float, float],
    header: str,
    items: Sequence[tuple[str, str]],
    ax_pt: tuple[float, float],
) -> None:
    x0, x1, y_c = bounds
    if not items:
        raise ValueError("Inline key requires at least one legend item.")
    w_pt, h_pt = ax_pt
    sw_w, sw_h = 4.2, 4.0 / h_pt
    hdr_w = _text_pt(header, font_pt("base"), "bold") * 1.03
    widths = [_text_pt(lbl) * 1.03 for lbl, _ in items]
    gh, gs, gi = 4.0, 1.6, 3.6
    need = hdr_w + gh + sum(sw_w + gs + w for w in widths) + gi * max(0, len(items) - 1)
    avail = (x1 - x0) * w_pt
    if need > avail > 0:
        shrink = min(1.8, (need - avail) / len(items))
        gh, gi = max(2.2, gh - shrink), max(2.0, gi - shrink)
    cx = x0
    ax.text(cx, y_c, header, fontweight="bold", color=INK, **_LEFT)
    cx += (hdr_w + gh) / w_pt
    for idx, ((lbl, col), wt) in enumerate(zip(items, widths, strict=True)):
        ax.barh(y_c, sw_w / w_pt, left=cx, height=sw_h, color=col, edgecolor="none", clip_on=False)
        cx += (sw_w + gs) / w_pt
        ax.text(cx, y_c, lbl, color=INK_SEC, **_LEFT)
        cx += wt / w_pt + (gi / w_pt if idx < len(items) - 1 else 0.0)


def _draw_stacked_bar(
    ax: Axes,
    bounds: tuple[float, float, float, float],
    segs: Sequence[tuple[int, str, str]],
    w_pt: float,
) -> None:
    x0, x1, y_c, bh = bounds
    total = sum(c for c, _, _ in segs)
    if total <= 0:
        raise ValueError("Stacked covariate bar has zero total children.")
    cx, y0 = x0, y_c - bh * 0.5
    for idx, (cnt, fcol, tcol) in enumerate(segs):
        sw = (x1 - x0) * (cnt / total)
        if sw <= 0:
            continue
        ax.barh(y_c, sw, left=cx, height=bh, color=fcol, edgecolor="none", clip_on=False, zorder=3)
        if idx > 0:
            ax.plot([cx, cx], [y0, y0 + bh], color=SURFACE, lw=0.65, zorder=4)
        if _text_pt(str(cnt)) + 1.4 <= sw * w_pt:
            ax.text(cx + sw * 0.5, y_c, str(cnt), color=tcol, zorder=4.5, **_CENTER)
        cx += sw


def _draw_covariates(
    ax: Axes, fig: Figure, cohort: Mapping[str, Any], panel_cfg: Mapping[str, Any]
) -> None:
    ax.axis("off")
    ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=[], yticks=[])
    pos = ax.get_position()
    w_pt = max(1.0, pos.width * fig.get_figwidth() * 72.0)
    h_pt = max(1.0, pos.height * fig.get_figheight() * 72.0)
    y_key = float(require_key(panel_cfg, "cov_key_y", "cohort_panel"))
    y_rows = tuple(float(v) for v in require_key(panel_cfg, "cov_row_ys", "cohort_panel"))
    bar_h = float(require_key(panel_cfg, "cov_bar_height", "cohort_panel"))
    for y_v, lbl in zip(y_rows, ("ADHD", "Non-ADHD"), strict=True):
        ax.text(0.0, y_v, lbl, color=INK, **_LEFT)
    x_s0 = max(0.155, (max(_text_pt("ADHD"), _text_pt("Non-ADHD")) + 4.5) / w_pt)
    sex_items = [("Girls", COL_SLATE), ("Boys", COL_PALE_SLATE)]
    age_items = [
        ("5\u20138", COL_PALE_GREY),
        ("9\u201312", COL_LIGHT_GREY),
        ("13\u201318", COL_CHARCOAL),
    ]
    _draw_inline_key(ax, (x_s0, 0.492, y_key), "Sex", sex_items, (w_pt, h_pt))
    _draw_inline_key(ax, (0.525, 1.0, y_key), "Age (yr)", age_items, (w_pt, h_pt))
    for y_v, cov in zip(y_rows, (cohort["adhd"], cohort["non_adhd"]), strict=True):
        sex_segs = [
            (int(cov["n_female"]), COL_SLATE, SURFACE),
            (int(cov["n_male"]), COL_PALE_SLATE, INK),
        ]
        age_segs = [
            (int(cov["n_age_5_8"]), COL_PALE_GREY, INK),
            (int(cov["n_age_9_12"]), COL_LIGHT_GREY, INK),
            (int(cov["n_age_13_18"]), COL_CHARCOAL, SURFACE),
        ]
        _draw_stacked_bar(ax, (x_s0, 0.492, y_v, bar_h), sex_segs, w_pt)
        _draw_stacked_bar(ax, (0.525, 1.0, y_v, bar_h), age_segs, w_pt)


def _draw_upset_top(
    ax_tl: Axes, ax_b: Axes, bars: Sequence[tuple[bool, bool, int, list[int]]], x_base: float
) -> tuple[float, float]:
    ax_tl.axis("off")
    ax_tl.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=[], yticks=[])
    swatches = (
        (0.82, COL_ADHD, "none", 0.0, None, "ADHD", INK),
        (0.58, COL_GREY, "none", 0.0, None, "Non-ADHD", INK),
        (0.32, COL_GREY, COL_CHARCOAL, 0.55, "///", "Drug-resistant", INK_SEC),
    )
    for y_sw, fc, ec, lw, ht, lbl, tc in swatches:
        rect = mpatches.Rectangle(
            (0.0, y_sw), 0.068, 0.145, fc=fc, ec=ec, lw=lw, hatch=ht, clip_on=False
        )
        ax_tl.add_patch(rect)
        ax_tl.text(0.10, y_sw + 0.070, lbl, color=tc, **_LEFT)
    ax_tl.text(x_base, 0.01, "Total", color=INK_SEC, ha="right", va="bottom")

    xlim, max_b = (-0.65, len(bars) - 0.30), max((c for _, _, c, _ in bars), default=1)
    for idx, (is_oth, is_adhd, cnt, _) in enumerate(bars):
        bcol = COL_SLATE if is_oth else (COL_ADHD if is_adhd else COL_GREY)
        tcol = COL_ADHD if (not is_oth and is_adhd) else COL_SLATE
        ax_b.bar(idx, cnt, width=0.62, color=bcol, zorder=3)
        ax_b.text(
            idx, cnt + max_b * 0.028, str(cnt), color=tcol, ha="center", va="bottom", clip_on=False
        )
    yticks = [
        int(t) for t in MaxNLocator(nbins=3, integer=True).tick_values(0, max_b) if 0 <= t <= max_b
    ]
    ax_b.set(xlim=xlim, ylim=(0.0, max_b * 1.26), xticks=[], yticks=yticks)
    ax_b.set_yticklabels([str(t) for t in yticks], color=INK_SEC)
    ax_b.spines["left"].set_bounds(0, yticks[-1])
    ax_b.tick_params(axis="y", pad=1.8, colors=INK_SEC)
    ax_b.set_ylabel("Children", fontsize=font_pt("base"), color=INK_SEC, labelpad=1.5)
    return xlim


def _draw_upset_sets(
    ax_s: Axes,
    fig: Figure,
    set_defs: Sequence[Mapping[str, Any]],
    set_totals: Sequence[int],
    epi_split: tuple[int, int],
    x_base: float,
    bar_max: float = 0.215,
) -> None:
    if not set_totals or max(set_totals) <= 0:
        raise ValueError("UpSet set totals must be non-empty and positive.")
    n_rows, max_tot = len(set_defs), max(set_totals)
    ax_s.axis("off")
    ax_s.set(xlim=(0.0, 1.0), ylim=(n_rows + 0.22, -0.45), xticks=[], yticks=[])
    w_pt = max(1.0, ax_s.get_position().width * fig.get_figwidth() * 72.0)
    for r_i, (sdef, tot) in enumerate(zip(set_defs, set_totals, strict=True)):
        blen = bar_max * (tot / max_tot)
        bleft = x_base - blen
        if sdef["key"] == "epilepsy" and tot > 0:
            n_res, n_non = epi_split
            if n_res + n_non <= 0:
                raise ValueError("Epilepsy set total is positive but split counts sum to zero.")
            w_res = blen * (n_res / (n_res + n_non))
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
            ax_s.add_patch(rect)
            ax_s.barh(
                r_i,
                blen - w_res,
                left=bleft + w_res,
                height=0.60,
                color=COL_PALE_SLATE,
                edgecolor="none",
                zorder=3.0,
            )
            ax_s.plot(
                [bleft + w_res] * 2,
                [r_i - 0.30, r_i + 0.30],
                color=COL_CHARCOAL,
                lw=0.55,
                zorder=3.6,
            )
            w_t = (_text_pt(str(n_res), font_pt("base"), "bold") * 1.12) / w_pt
            ax_s.text(
                x_base + 0.02, r_i, str(n_res), fontweight="bold", color=COL_CHARCOAL, **_LEFT
            )
            ax_s.text(x_base + 0.02 + w_t, r_i, f"+{n_non}", color=INK_SEC, **_LEFT)
        else:
            col = resolve_color(str(sdef["color"]))
            ax_s.barh(r_i, blen, left=bleft, height=0.60, color=col, edgecolor="none", zorder=3)
        ax_s.text(bleft - 0.016, r_i, str(tot), color=INK_SEC, **_RIGHT)
        ax_s.text(0.968, r_i, str(sdef["label"]), color=INK, ha="right", va="center")
    ax_s.plot([x_base, x_base], [-0.42, n_rows - 0.55], color=INK_SEC, lw=0.55, zorder=4)


def _draw_upset_matrix(
    ax_s: Axes,
    ax_m: Axes,
    set_defs: Sequence[Mapping[str, Any]],
    bars: Sequence[tuple[bool, bool, int, list[int]]],
    xlim: tuple[float, float],
    dividers: Sequence[float],
) -> None:
    n_rows = len(set_defs)
    ax_m.axis("off")
    ax_m.set(xlim=xlim, ylim=(n_rows + 0.22, -0.45), xticks=[], yticks=[])
    for y_div in dividers:
        if y_div < n_rows - 0.5:
            ax_s.axhline(y_div, color=COL_DIVIDER, lw=0.45, zorder=1.5)
            ax_m.axhline(y_div, color=COL_DIVIDER, lw=0.45, zorder=1.5)
    for c_i, (is_oth, is_adhd, _, active) in enumerate(bars):
        if is_oth:
            ax_m.plot([c_i, c_i], [0.0, n_rows - 1.0], color=COL_PALE_GREY, lw=0.70, ls=":")
            for r in range(n_rows):
                ax_m.plot(
                    [c_i - 0.19, c_i + 0.19],
                    [r, r],
                    color=COL_GREY,
                    lw=1.05,
                    solid_capstyle="round",
                    zorder=3.2,
                )
            ax_m.text(
                c_i + 0.24,
                n_rows - 0.38,
                "Other",
                color=COL_SLATE,
                ha="right",
                va="top",
                clip_on=False,
            )
            continue
        inactive = [r for r in range(n_rows) if r not in set(active)]
        if inactive:
            ax_m.scatter(
                [c_i] * len(inactive),
                inactive,
                s=7.5,
                color=COL_DIVIDER,
                edgecolors="none",
                zorder=2,
            )
        if len(active) >= 2:
            lcol = COL_ADHD if is_adhd else COL_GREY
            ax_m.plot(
                [c_i, c_i],
                [min(active), max(active)],
                color=lcol,
                lw=0.95,
                solid_capstyle="round",
                zorder=3,
            )
        for r in active:
            col = resolve_color(str(set_defs[r]["color"]))
            ax_m.scatter(
                [c_i], [r], s=14.5, color=col, edgecolors=SURFACE, linewidths=0.35, zorder=4
            )


def draw_cohort_panel(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], cohort: Mapping[str, Any]
) -> None:
    """Draw the cohort covariate and UpSet overview panel directly from ``cohort``."""
    df: pd.DataFrame = cohort["upset"]
    min_bar = int(require_key(panel_cfg, "min_bar_count", "cohort_panel"))
    has_other = bool(((~df["adhd_med"].isin(_PRIMARY_MEDS)) & (df["count"] > 0)).any())
    set_defs = [
        s
        for s in require_key(panel_cfg, "sets", "cohort_panel")
        if s["key"] != "other_stimulant" or has_other
    ]
    set_totals = [int(df.loc[_set_mask(df, s["key"]), "count"].sum()) for s in set_defs]
    masks = [_set_mask(df, s["key"]).to_numpy(bool) for s in set_defs]
    bars: list[tuple[bool, bool, int, list[int]]] = [
        (False, int(r["adhd"]) == 1, int(r["count"]), [i for i, m in enumerate(masks) if m[pos]])
        for pos, (_, r) in enumerate(df.iterrows())
        if int(r["count"]) >= min_bar
    ]
    if (oth := int(df.loc[df["count"] < min_bar, "count"].sum())) > 0:
        bars.append((True, False, oth, []))
    if not bars:
        raise ValueError("UpSet panel resolved zero non-empty bars.")

    h_ratios = list(require_key(panel_cfg, "height_ratios", "cohort_panel"))
    panel_hspace = float(require_key(panel_cfg, "panel_hspace", "cohort_panel"))
    gs_out = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=subspec, height_ratios=h_ratios, hspace=panel_hspace
    )
    ax_h = fig.add_subplot(gs_out[0, 0])
    ax_h.axis("off")
    ax_h.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=[], yticks=[])
    ax_h.set_title(str(require_key(panel_cfg, "title", "cohort_panel")))
    sub_tpl = panel_cfg.get("subtitle_template")
    if sub_tpl is not None and str(sub_tpl):
        kw = {
            "fontsize": font_pt("label"),
            "fontweight": "bold",
            "color": INK,
            "ha": "left",
            "va": "top",
            "clip_on": False,
        }
        ax_h.text(0.0, 0.88, str(sub_tpl).format(**cohort), **kw)
    _draw_covariates(fig.add_subplot(gs_out[1, 0]), fig, cohort, panel_cfg)

    u_h_ratios = list(require_key(panel_cfg, "upset_height_ratios", "cohort_panel"))
    u_w_ratios = list(require_key(panel_cfg, "upset_width_ratios", "cohort_panel"))
    upset_hspace = float(require_key(panel_cfg, "upset_hspace", "cohort_panel"))
    gs_u = gridspec.GridSpecFromSubplotSpec(
        2,
        2,
        subplot_spec=gs_out[2, 0],
        height_ratios=u_h_ratios,
        width_ratios=u_w_ratios,
        hspace=upset_hspace,
        wspace=0.0,
    )
    x_base = float(require_key(panel_cfg, "upset_x_base", "cohort_panel"))
    bar_max = float(require_key(panel_cfg, "upset_bar_max", "cohort_panel"))
    xlim = _draw_upset_top(fig.add_subplot(gs_u[0, 0]), fig.add_subplot(gs_u[0, 1]), bars, x_base)
    ax_s, ax_m = fig.add_subplot(gs_u[1, 0]), fig.add_subplot(gs_u[1, 1])
    epi_split = (
        int(cohort["all"]["n_asm_resistant"]),
        int(cohort["all"]["n_epilepsy_not_resistant"]),
    )
    _draw_upset_sets(ax_s, fig, set_defs, set_totals, epi_split, x_base, bar_max=bar_max)
    _draw_upset_matrix(
        ax_s,
        ax_m,
        set_defs,
        bars,
        xlim,
        list(require_key(panel_cfg, "dividers", "cohort_panel")),
    )
