"""Cohort composition panel (sex, age group, comorbidities, and ADHD medication UpSet)."""

from __future__ import annotations

from collections.abc import Mapping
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

from eeg_adhd_epilepsy.viz.decoding_style import (
    COL_ADHD_DIAG,
    COL_DIVIDER,
    COL_NON_ADHD_DIAG,
    INK,
    INK_SEC,
    MEDICATION_COLORS,
    MEDICATION_LABELS,
    PANEL_TITLE_PAD_PT,
    SURFACE,
)

__all__ = ["draw_cohort_panel"]

_COL_COMORB = "#9CA3AF"
_COL_DRUG_RES_FILL = "#6B7280"
_COL_DRUG_RES_EDGE = "#374151"
_COL_EPI_NONRES = "#CBD5E1"
_COL_OTHER_BAR = "#4B5563"
_COL_EMPTY_DOT = "#E5E7EB"
_COL_SEX_GIRLS = "#4B5563"
_COL_SEX_BOYS = "#CBD5E1"
_COL_AGE_5_8 = "#D1D5DB"
_COL_AGE_9_12 = "#9CA3AF"
_COL_AGE_13_18 = "#374151"
_PRIMARY_MEDS = {"none", "methylphenidate", "lisdexamfetamine"}

_SET_SPEC: tuple[tuple[str, str, str], ...] = (
    ("adhd", "ADHD", COL_ADHD_DIAG),
    ("non_adhd", "Non-ADHD", COL_NON_ADHD_DIAG),
    ("epilepsy", "Epilepsy", _COL_COMORB),
    ("autism", "Autism", _COL_COMORB),
    ("methylphenidate", MEDICATION_LABELS["methylphenidate"], MEDICATION_COLORS["methylphenidate"]),
    (
        "lisdexamfetamine",
        MEDICATION_LABELS["lisdexamfetamine"],
        MEDICATION_COLORS["lisdexamfetamine"],
    ),
    ("other_stimulant", MEDICATION_LABELS["other_stimulant"], MEDICATION_COLORS["other_stimulant"]),
)


def _measure_text_pt(text: str, fontsize: float, fontweight: str = "normal") -> float:
    prop = FontProperties(family="sans-serif", weight=fontweight, size=fontsize)
    return float(TextPath((0.0, 0.0), text, prop=prop).get_extents().width)


def _set_mask(df: pd.DataFrame, key: str) -> pd.Series:
    if key == "adhd":
        return df["adhd"] == 1
    if key == "non_adhd":
        return df["adhd"] == 0
    if key in ("epilepsy", "autism"):
        return df[key] == 1
    if key in ("methylphenidate", "lisdexamfetamine"):
        return df["adhd_med"] == key
    return ~df["adhd_med"].isin(_PRIMARY_MEDS)


def _draw_inline_key(
    ax: Axes,
    bounds: tuple[float, float, float],
    header: str,
    items: list[tuple[str, str]],
    ax_size_pt: tuple[float, float],
) -> None:
    x0, x1, y_c = bounds
    ax_w_pt, ax_h_pt = ax_size_pt
    sw_w_pt, sw_h_ax = 4.2, 4.0 / ax_h_pt
    hdr_w = _measure_text_pt(header, 6.0, "bold") * 1.03
    widths = [_measure_text_pt(lbl, 6.0) * 1.03 for lbl, _ in items]
    gap_h, gap_s, gap_i = 4.0, 1.6, 3.6
    needed = (
        hdr_w + gap_h + sum(sw_w_pt + gap_s + w for w in widths) + gap_i * max(0, len(items) - 1)
    )
    avail = (x1 - x0) * ax_w_pt
    if needed > avail > 0:
        shrink = min(1.8, (needed - avail) / max(1, len(items)))
        gap_h, gap_i = max(2.2, gap_h - shrink), max(2.0, gap_i - shrink)
    cur_x = x0
    ax.text(
        cur_x,
        y_c,
        header,
        fontsize=6.0,
        fontweight="bold",
        color=INK,
        ha="left",
        va="center",
        clip_on=False,
    )
    cur_x += (hdr_w + gap_h) / ax_w_pt
    for idx, ((lbl, col), w_pt) in enumerate(zip(items, widths, strict=True)):
        ax.add_patch(
            mpatches.Rectangle(
                (cur_x, y_c - sw_h_ax * 0.5),
                sw_w_pt / ax_w_pt,
                sw_h_ax,
                facecolor=col,
                edgecolor="none",
                clip_on=False,
            )
        )
        cur_x += (sw_w_pt + gap_s) / ax_w_pt
        ax.text(cur_x, y_c, lbl, fontsize=6.0, color=INK_SEC, ha="left", va="center", clip_on=False)
        cur_x += w_pt / ax_w_pt + (gap_i / ax_w_pt if idx < len(items) - 1 else 0.0)


def _draw_stacked_bar_row(
    ax: Axes,
    bounds: tuple[float, float, float, float],
    segments: list[tuple[int, str, str]],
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
        ax.add_patch(
            mpatches.Rectangle(
                (cur_x, y0), seg_w, bar_h, facecolor=fcol, edgecolor="none", clip_on=False, zorder=3
            )
        )
        if idx > 0:
            ax.plot([cur_x, cur_x], [y0, y0 + bar_h], color=SURFACE, lw=0.65, zorder=4)
        if _measure_text_pt(str(cnt), 6.0) + 1.4 <= seg_w * ax_w_pt:
            ax.text(
                cur_x + seg_w * 0.5,
                y_c,
                str(cnt),
                fontsize=6.0,
                color=tcol,
                ha="center",
                va="center",
                clip_on=False,
                zorder=4.5,
            )
        cur_x += seg_w


def _draw_upset_body(
    fig: Figure,
    gs_upset: gridspec.GridSpecFromSubplotSpec,
    bars: list[dict[str, Any]],
    set_defs: list[tuple[str, str, str]],
    set_totals: list[int],
    epi_split: tuple[int, int],
) -> None:
    ax_tl, ax_bars = fig.add_subplot(gs_upset[0, 0]), fig.add_subplot(gs_upset[0, 1])
    ax_sets, ax_mat = fig.add_subplot(gs_upset[1, 0]), fig.add_subplot(gs_upset[1, 1])
    for ax in (ax_tl, ax_bars, ax_sets, ax_mat):
        ax.set_facecolor(SURFACE)

    x_base, max_span = 0.375, 0.215
    ax_tl.axis("off")
    ax_tl.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    for y_sw, fcol, ecol, lw, hatch, lbl, tcol in (
        (0.82, COL_ADHD_DIAG, "none", 0.0, None, "ADHD", INK),
        (0.58, COL_NON_ADHD_DIAG, "none", 0.0, None, "Non-ADHD", INK),
        (0.32, _COL_DRUG_RES_FILL, _COL_DRUG_RES_EDGE, 0.55, "///", "Drug-resistant", INK_SEC),
    ):
        ax_tl.add_patch(
            mpatches.Rectangle(
                (0.0, y_sw),
                0.068,
                0.145,
                facecolor=fcol,
                edgecolor=ecol,
                linewidth=lw,
                hatch=hatch,
                clip_on=False,
            )
        )
        ax_tl.text(
            0.10, y_sw + 0.070, lbl, fontsize=6.0, color=tcol, ha="left", va="center", clip_on=False
        )
    ax_tl.text(x_base, 0.01, "Total", fontsize=6.0, color=INK_SEC, ha="right", va="bottom")

    xlim = (-0.65, len(bars) - 0.30)
    max_bar = max((b["count"] for b in bars), default=1)
    for idx, bar in enumerate(bars):
        ax_bars.bar(idx, bar["count"], width=0.62, color=bar["bar_color"], zorder=3)
        ax_bars.text(
            idx,
            bar["count"] + max_bar * 0.028,
            str(bar["count"]),
            fontsize=6.0,
            color=bar["txt_color"],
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
    ax_bars.set_yticklabels([str(t) for t in yticks], fontsize=6.0, color=INK_SEC)
    for sp in ("top", "right"):
        ax_bars.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_bars.spines[sp].set(linewidth=0.55, color=INK_SEC)
    ax_bars.spines["left"].set_bounds(0, yticks[-1])
    ax_bars.tick_params(axis="y", length=2.0, width=0.55, pad=1.8, colors=INK_SEC)
    ax_bars.set_ylabel("Children", fontsize=6.0, color=INK_SEC, labelpad=1.5)

    n_rows = len(set_defs)
    n_res, n_nonres = epi_split
    max_tot = max(set_totals) if set_totals else 1
    ax_sets.axis("off")
    ax_sets.set(xlim=(0.0, 1.0), ylim=(n_rows + 0.22, -0.45))
    ax_w_pt = max(1.0, ax_sets.get_position().width * fig.get_figwidth() * 72.0)
    for r_i, ((key, lbl, col), tot) in enumerate(zip(set_defs, set_totals, strict=True)):
        blen = max_span * (tot / max_tot)
        bleft = x_base - blen
        if key == "epilepsy":
            w_res = blen * (n_res / tot)
            ax_sets.add_patch(
                mpatches.Rectangle(
                    (bleft, r_i - 0.30),
                    w_res,
                    0.60,
                    facecolor=_COL_DRUG_RES_FILL,
                    edgecolor=_COL_DRUG_RES_EDGE,
                    linewidth=0.55,
                    hatch="///",
                    zorder=3.2,
                )
            )
            ax_sets.add_patch(
                mpatches.Rectangle(
                    (bleft + w_res, r_i - 0.30),
                    blen - w_res,
                    0.60,
                    facecolor=_COL_EPI_NONRES,
                    edgecolor="none",
                    zorder=3.0,
                )
            )
            ax_sets.plot(
                [bleft + w_res, bleft + w_res],
                [r_i - 0.30, r_i + 0.30],
                color=_COL_DRUG_RES_EDGE,
                lw=0.55,
                zorder=3.6,
            )
            w_txt = (_measure_text_pt(str(n_res), 6.0, "bold") * 1.04) / ax_w_pt
            ax_sets.text(
                x_base + 0.02,
                r_i,
                str(n_res),
                fontsize=6.0,
                fontweight="bold",
                color=_COL_DRUG_RES_EDGE,
                ha="left",
                va="center",
                clip_on=False,
            )
            ax_sets.text(
                x_base + 0.02 + w_txt,
                r_i,
                f"+{n_nonres}",
                fontsize=6.0,
                color=INK_SEC,
                ha="left",
                va="center",
                clip_on=False,
            )
        else:
            ax_sets.barh(
                r_i, width=blen, left=bleft, height=0.60, color=col, edgecolor="none", zorder=3
            )
        ax_sets.text(
            bleft - 0.016,
            r_i,
            str(tot),
            fontsize=6.0,
            color=INK_SEC,
            ha="right",
            va="center",
            clip_on=False,
        )
        ax_sets.text(0.968, r_i, lbl, fontsize=6.0, color=INK, ha="right", va="center")
    ax_sets.plot([x_base, x_base], [-0.42, n_rows - 0.55], color=INK_SEC, lw=0.55, zorder=4)

    ax_mat.axis("off")
    ax_mat.set(xlim=xlim, ylim=(n_rows + 0.22, -0.45))
    for y_div in (1.5, 3.5):
        if y_div < n_rows - 0.5:
            ax_sets.axhline(y_div, color=COL_DIVIDER, lw=0.45, zorder=1.5)
            ax_mat.axhline(y_div, color=COL_DIVIDER, lw=0.45, zorder=1.5)
    for c_i, bar in enumerate(bars):
        if bar["kind"] == "other":
            ax_mat.plot([c_i, c_i], [0.0, n_rows - 1.0], color="#D1D5DB", lw=0.70, ls=":")
            for r in range(n_rows):
                ax_mat.plot(
                    [c_i - 0.19, c_i + 0.19],
                    [r, r],
                    color="#6B7280",
                    lw=1.05,
                    solid_capstyle="round",
                    zorder=3.2,
                )
            ax_mat.text(
                c_i + 0.24,
                n_rows - 0.38,
                "Other",
                fontsize=6.0,
                color=_COL_OTHER_BAR,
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
                color=_COL_EMPTY_DOT,
                edgecolors="none",
                zorder=2,
            )
        if len(active) >= 2:
            ax_mat.plot(
                [c_i, c_i],
                [min(active), max(active)],
                color=bar["line_color"],
                lw=0.95,
                solid_capstyle="round",
                zorder=3,
            )
        for r in active:
            ax_mat.scatter(
                [c_i],
                [r],
                s=14.5,
                color=set_defs[r][2],
                edgecolors=SURFACE,
                linewidths=0.35,
                zorder=4,
            )


def draw_cohort_panel(
    fig: Figure,
    subspec: SubplotSpec,
    data: Mapping[str, Any],
    *,
    min_bar_count: int = 10,
) -> list[dict[str, Any]]:
    """Draw the cohort overview panel into ``subspec`` and return plotted count records."""
    df: pd.DataFrame = data["upset"]
    has_other = bool(((~df["adhd_med"].isin(_PRIMARY_MEDS)) & (df["count"] > 0)).any())
    set_defs = [s for s in _SET_SPEC if s[0] != "other_stimulant" or has_other]
    set_totals = [int(df.loc[_set_mask(df, key), "count"].sum()) for key, _, _ in set_defs]

    df_indiv = df.loc[df["count"] >= min_bar_count].reset_index(drop=True)
    df_small = df.loc[df["count"] < min_bar_count].reset_index(drop=True)
    bars: list[dict[str, Any]] = []
    for _, row in df_indiv.iterrows():
        is_adhd = int(row["adhd"]) == 1
        single = pd.DataFrame([row])
        active = [
            idx for idx, (key, _, _) in enumerate(set_defs) if bool(_set_mask(single, key).iloc[0])
        ]
        bars.append(
            {
                "kind": "individual",
                "count": int(row["count"]),
                "bar_color": COL_ADHD_DIAG if is_adhd else COL_NON_ADHD_DIAG,
                "line_color": COL_ADHD_DIAG if is_adhd else COL_NON_ADHD_DIAG,
                "txt_color": COL_ADHD_DIAG if is_adhd else _COL_OTHER_BAR,
                "active_rows": active,
            }
        )
    other_cnt = int(df_small["count"].sum())
    if other_cnt > 0:
        bars.append(
            {
                "kind": "other",
                "count": other_cnt,
                "bar_color": _COL_OTHER_BAR,
                "line_color": "#6B7280",
                "txt_color": _COL_OTHER_BAR,
                "active_rows": [],
            }
        )

    gs_outer = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=subspec, height_ratios=[0.064, 0.196, 0.740], hspace=0.055
    )
    ax_hdr = fig.add_subplot(gs_outer[0, 0])
    ax_hdr.axis("off")
    ax_hdr.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    ax_hdr.set_title(
        "a   Cohort", loc="left", fontsize=7.2, fontweight="bold", color=INK, pad=PANEL_TITLE_PAD_PT
    )
    subtitle = (
        f"Medicated ADHD and non-ADHD children "
        f"({data['cohort_total']:,} of {data['analysed_total']:,})"
    )
    ax_hdr.text(
        0.0,
        0.88,
        subtitle,
        fontsize=6.2,
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
        clip_on=False,
    )

    ax_cov = fig.add_subplot(gs_outer[1, 0])
    ax_cov.axis("off")
    ax_cov.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    pos = ax_cov.get_position()
    ax_w_pt = max(1.0, pos.width * fig.get_figwidth() * 72.0)
    ax_h_pt = max(1.0, pos.height * fig.get_figheight() * 72.0)
    for y_val, lbl in ((0.51, "ADHD"), (0.16, "Non-ADHD")):
        ax_cov.text(0.0, y_val, lbl, fontsize=6.0, color=INK, ha="left", va="center", clip_on=False)
    x_sex0 = max(
        0.155,
        (max(_measure_text_pt("ADHD", 6.0), _measure_text_pt("Non-ADHD", 6.0)) + 4.5) / ax_w_pt,
    )
    _draw_inline_key(
        ax_cov,
        (x_sex0, 0.492, 0.88),
        "Sex",
        [("Girls", _COL_SEX_GIRLS), ("Boys", _COL_SEX_BOYS)],
        (ax_w_pt, ax_h_pt),
    )
    _draw_inline_key(
        ax_cov,
        (0.525, 1.000, 0.88),
        "Age (yr)",
        [("5\u20138", _COL_AGE_5_8), ("9\u201312", _COL_AGE_9_12), ("13\u201318", _COL_AGE_13_18)],
        (ax_w_pt, ax_h_pt),
    )
    for y_val, cov in ((0.51, data["adhd"]), (0.16, data["non_adhd"])):
        _draw_stacked_bar_row(
            ax_cov,
            (x_sex0, 0.492, y_val, 0.27),
            [
                (int(cov["n_female"]), _COL_SEX_GIRLS, SURFACE),
                (int(cov["n_male"]), _COL_SEX_BOYS, INK),
            ],
            ax_w_pt,
        )
        _draw_stacked_bar_row(
            ax_cov,
            (0.525, 1.000, y_val, 0.27),
            [
                (int(cov["n_age_5_8"]), _COL_AGE_5_8, INK),
                (int(cov["n_age_9_12"]), _COL_AGE_9_12, INK),
                (int(cov["n_age_13_18"]), _COL_AGE_13_18, SURFACE),
            ],
            ax_w_pt,
        )

    gs_upset = gridspec.GridSpecFromSubplotSpec(
        2,
        2,
        subplot_spec=gs_outer[2, 0],
        height_ratios=[0.74, 1.30],
        width_ratios=[1.05, 1.53],
        hspace=0.05,
        wspace=0.00,
    )
    epi_split = (int(data["all"]["n_asm_resistant"]), int(data["all"]["n_epilepsy_not_resistant"]))
    _draw_upset_body(fig, gs_upset, bars, set_defs, set_totals, epi_split)

    src = data["sources"]
    records: list[dict[str, Any]] = [
        {
            "panel": "a",
            "element_type": "cohort_flow",
            "label": "Children recorded",
            "value": data["raw_total"],
            "source_file": src["exclusion"],
        },
        {
            "panel": "a",
            "element_type": "cohort_flow",
            "label": "Analysed",
            "value": data["analysed_total"],
            "source_file": src["covariates"],
        },
        {
            "panel": "a",
            "element_type": "cohort_flow",
            "label": "Excluded",
            "value": data["excluded_total"],
            "source_file": src["exclusion"],
        },
        {
            "panel": "a",
            "element_type": "epilepsy_split",
            "label": "Epilepsy | Drug-resistant",
            "value": epi_split[0],
            "source_file": src["covariates"],
        },
        {
            "panel": "a",
            "element_type": "epilepsy_split",
            "label": "Epilepsy | Not drug-resistant",
            "value": epi_split[1],
            "source_file": src["covariates"],
        },
    ]
    for lbl, cov in (("ADHD", data["adhd"]), ("Non-ADHD", data["non_adhd"])):
        for k, sub_lbl in (
            ("n_female", "Girls"),
            ("n_male", "Boys"),
            ("n_age_5_8", "5-8 years"),
            ("n_age_9_12", "9-12 years"),
            ("n_age_13_18", "13-18 years"),
        ):
            records.append(
                {
                    "panel": "a",
                    "element_type": "covariate",
                    "label": f"{lbl} | {sub_lbl}",
                    "value": int(cov[k]),
                    "source_file": src["covariates"],
                }
            )
    for bar in bars:
        records.append(
            {
                "panel": "a",
                "element_type": bar["kind"],
                "label": bar["kind"],
                "value": bar["count"],
                "source_file": src["upset"],
            }
        )
    for (_, lbl, _), tot in zip(set_defs, set_totals, strict=True):
        records.append(
            {
                "panel": "a",
                "element_type": "set_total",
                "label": lbl,
                "value": tot,
                "source_file": src["upset"],
            }
        )
    return records
