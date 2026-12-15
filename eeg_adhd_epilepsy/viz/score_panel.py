"""Three-eye-state score panel comparing matched EEG, unmatched EEG, and covariates-only AUC."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec

from eeg_adhd_epilepsy.analysis.decoding_summary import (
    DEFAULT_COVERAGE_FRACTION,
    highest_score_over_analyses,
)
from eeg_adhd_epilepsy.viz.decoding_style import (
    COL_CHANCE_BAND,
    COL_CHANCE_EDGE,
    COL_CHANCE_LINE,
    COL_COV,
    COL_DIVIDER,
    INK,
    INK_SEC,
    PANEL_TITLE_PAD_PT,
    SURFACE,
    THREE_EYE_SCOPES,
)

__all__ = ["draw_score_panel"]

_SERIES_DEFS: tuple[tuple[float, bool, str, str], ...] = (
    (+0.24, True, "descriptors", "matched_eeg"),
    (0.00, False, "descriptors", "unmatched_eeg"),
    (-0.24, False, "metadata", "covariates_only"),
)


def _draw_series_point(
    axes: tuple[Axes, Axes, Axes],
    y_pos: float,
    spec: Mapping[str, Any],
    scope_info: tuple[int, str, str],
    item: tuple[bool, str, str, dict[str, Any], Mapping[str, Any]],
    *,
    show_fair: bool,
    source_file: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    ax_p, ax_a, ax_n = axes
    c_idx, scope, scope_lbl = scope_info
    is_mat, kind, s_name, summary, chance = item
    col_grp = str(spec["color"])

    hi_val = chance.get("highest_auc", np.nan)
    hi_auc = float(hi_val) if pd.notna(hi_val) else float(summary["highest_auc"])
    p95_val = chance.get("chance_p95", np.nan) if kind == "descriptors" else np.nan
    chance_p95 = float(p95_val) if pd.notna(p95_val) else float("nan")
    has_band = bool(kind == "descriptors" and np.isfinite(chance_p95))
    p_val = float(chance.get("p_highest", np.nan)) if has_band else float("nan")

    n_pos = (
        int(round(chance["n_pos_best"]))
        if pd.notna(chance.get("n_pos_best"))
        else int(summary["n_pos_best"])
    )
    n_neg = (
        int(round(chance["n_neg_best"]))
        if pd.notna(chance.get("n_neg_best"))
        else int(summary["n_neg_best"])
    )
    n_ch = (
        int(round(chance["n_children_best"]))
        if pd.notna(chance.get("n_children_best"))
        else int(summary["n_children_best"])
    )

    if has_band and chance_p95 > 0.50:
        ax_p.barh(
            y_pos,
            chance_p95 - 0.50,
            left=0.50,
            height=0.145,
            color=COL_CHANCE_BAND,
            edgecolor=COL_CHANCE_EDGE,
            linewidth=0.35,
            zorder=1.6,
        )
    if show_fair and pd.notna(chance.get("fair_auc")):
        f_col = COL_COV if kind == "metadata" else col_grp
        if pd.notna(chance.get("fair_ci95_low")) and pd.notna(chance.get("fair_ci95_high")):
            ax_p.plot(
                [chance["fair_ci95_low"], chance["fair_ci95_high"]],
                [y_pos, y_pos],
                color=f_col,
                lw=0.85,
                zorder=3.0,
            )
        ax_p.plot(
            chance["fair_auc"],
            y_pos,
            marker="D",
            markersize=3.1,
            markerfacecolor=SURFACE,
            markeredgecolor=f_col,
            markeredgewidth=0.75,
            linestyle="None",
            zorder=3.8,
        )

    peak: dict[str, Any] | None = None
    if kind == "metadata":
        ax_p.plot(
            hi_auc,
            y_pos,
            marker="s",
            markersize=3.5,
            markerfacecolor=COL_COV,
            markeredgecolor=SURFACE,
            markeredgewidth=0.35,
            linestyle="None",
            zorder=4.2,
        )
    elif is_mat:
        ax_p.plot(
            hi_auc,
            y_pos,
            marker="o",
            markersize=3.9,
            markerfacecolor=col_grp,
            markeredgecolor=SURFACE,
            markeredgewidth=0.40,
            linestyle="None",
            zorder=4.6,
        )
        peak = {
            "cohort": summary["cohort"],
            "scope": scope,
            "group_label": spec["label"],
            "group_color": col_grp,
            "n_children_best": n_ch,
            "highest_auc": hi_auc,
        }
    else:
        ax_p.plot(
            hi_auc,
            y_pos,
            marker="o",
            markersize=3.7,
            markerfacecolor=SURFACE,
            markeredgecolor=col_grp,
            markeredgewidth=0.90,
            linestyle="None",
            zorder=4.4,
        )

    above = bool(has_band and (hi_auc > chance_p95 + 1e-12))
    auc_col = col_grp if (kind == "descriptors" and above) else INK_SEC
    auc_fw = "bold" if (kind == "descriptors" and above) else "normal"
    ax_a.text(
        0.50,
        y_pos,
        f"{hi_auc:.3f}",
        fontsize=6.3,
        fontweight=auc_fw,
        color=auc_col,
        ha="center",
        va="center",
    )
    ax_n.text(
        0.50,
        y_pos,
        f"{n_pos}/{n_neg}",
        fontsize=6.3,
        color=INK_SEC if kind == "metadata" else INK,
        ha="center",
        va="center",
    )

    rec = {
        "panel": "c",
        "subpanel": f"c{c_idx + 1}",
        "scope": scope,
        "scope_label": scope_lbl,
        "row_label": spec["label"],
        "group_key": spec.get("group_key", ""),
        "cohort": summary["cohort"],
        "target": summary["target"],
        "series": s_name,
        "matched": is_mat,
        "kind": kind,
        "above_chance": above,
        "n_total": summary["n_total"],
        "n_kept": summary["n_kept"],
        "n_children_best": n_ch,
        "n_pos_best": n_pos,
        "n_neg_best": n_neg,
        "highest_auc": hi_auc,
        "chance_p95": chance_p95,
        "p_highest": p_val,
        "fair_auc": float(chance["fair_auc"]) if pd.notna(chance.get("fair_auc")) else float("nan"),
        "fair_ci95_low": float(chance["fair_ci95_low"])
        if pd.notna(chance.get("fair_ci95_low"))
        else float("nan"),
        "fair_ci95_high": float(chance["fair_ci95_high"])
        if pd.notna(chance.get("fair_ci95_high"))
        else float("nan"),
        "source_file": source_file,
    }
    return rec, peak


def draw_score_panel(
    fig: Figure,
    subspec: SubplotSpec,
    row_specs: Sequence[Mapping[str, Any]],
    summary_df: pd.DataFrame,
    chance_df: pd.DataFrame | None = None,
    *,
    title: str = "c   Medicated ADHD against non-ADHD children, by comorbidity",
    title_x: float = 0.0,
    show_fair: bool = False,
    coverage_fraction: float = DEFAULT_COVERAGE_FRACTION,
    source_file: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Draw the three-eye-state score panel and return ``(records, matched_peaks)``."""
    indexed = (
        chance_df.set_index(["cohort", "target", "matched", "scope", "kind"])
        if chance_df is not None and not chance_df.empty
        else None
    )
    cells: dict[
        tuple[int, str], list[tuple[float, bool, str, str, dict[str, Any], Mapping[str, Any]]]
    ] = {}
    x_vals: list[float] = []
    for r_idx, spec in enumerate(row_specs):
        coh, tgt = spec.get("cohort"), str(spec.get("target", "med_adhd_vs_ctrl"))
        for scope, _ in THREE_EYE_SCOPES:
            items = []
            for dy, is_mat, kind, s_name in _SERIES_DEFS:
                if coh is None:
                    continue
                summary = highest_score_over_analyses(
                    summary_df,
                    cohort=str(coh),
                    target=tgt,
                    matched=is_mat,
                    scope=scope,
                    kind=kind,
                    coverage_fraction=coverage_fraction,
                )
                if summary is None:
                    continue
                key = (str(coh), tgt, is_mat, scope, kind)
                chance: Mapping[str, Any] = {}
                if indexed is not None and key in indexed.index:
                    row_hit = indexed.loc[key]
                    chance = (
                        row_hit.iloc[0].to_dict()
                        if isinstance(row_hit, pd.DataFrame)
                        else row_hit.to_dict()
                    )
                hi = (
                    float(chance["highest_auc"])
                    if pd.notna(chance.get("highest_auc"))
                    else float(summary["highest_auc"])
                )
                x_vals.append(hi)
                if kind == "descriptors" and pd.notna(chance.get("chance_p95")):
                    x_vals.append(float(chance["chance_p95"]))
                if show_fair:
                    x_vals.extend(
                        float(chance[k])
                        for k in ("fair_auc", "fair_ci95_low", "fair_ci95_high")
                        if pd.notna(chance.get(k))
                    )
                items.append((dy, is_mat, kind, s_name, summary, chance))
            cells[(r_idx, scope)] = items

    vmin, vmax = (min(x_vals), max(x_vals)) if x_vals else (0.45, 0.75)
    x_lo, x_hi = round(min(vmin, 0.485) - 0.016, 3), round(max(vmax, 0.705) + 0.016, 3)
    xticks = ([0.4] if vmin <= 0.405 else []) + [0.5, 0.6, 0.7] + ([0.8] if vmax >= 0.785 else [])

    n_rows = len(row_specs)
    hdr_ratio = 0.088 if n_rows <= 4 else (0.072 if n_rows <= 6 else 0.055)
    outer = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=subspec, height_ratios=[hdr_ratio, 1.0 - hdr_ratio], hspace=0.16
    )
    ax_hdr = fig.add_subplot(outer[0, 0])
    ax_hdr.axis("off")
    ax_hdr.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    if title:
        ax_hdr.set_title(
            title,
            loc="left",
            x=title_x,
            fontsize=7.2,
            fontweight="bold",
            color=INK,
            pad=PANEL_TITLE_PAD_PT,
        )
    handles: list[Any] = [
        mlines.Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markersize=3.2,
            markerfacecolor=INK,
            markeredgecolor=SURFACE,
            markeredgewidth=0.35,
            label="EEG, matched",
        ),
        mlines.Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markersize=3.2,
            markerfacecolor=SURFACE,
            markeredgecolor=INK,
            markeredgewidth=0.85,
            label="EEG, not matched",
        ),
        mlines.Line2D(
            [],
            [],
            marker="s",
            linestyle="None",
            markersize=3.2,
            markerfacecolor=COL_COV,
            markeredgecolor=SURFACE,
            markeredgewidth=0.35,
            label="Covariates only",
        ),
        mpatches.Patch(
            facecolor=COL_CHANCE_BAND,
            edgecolor=COL_CHANCE_EDGE,
            linewidth=0.40,
            label="Chance (95%)",
        ),
    ]
    if show_fair:
        handles.append(
            mlines.Line2D(
                [],
                [],
                marker="D",
                linestyle="-",
                linewidth=0.85,
                markersize=3.0,
                color=INK,
                markerfacecolor=SURFACE,
                markeredgecolor=INK,
                markeredgewidth=0.75,
                label="5-part fair (95% CI)",
            )
        )
    ax_hdr.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(title_x, 1.02),
        ncol=len(handles),
        frameon=False,
        fontsize=6.0,
        handlelength=1.0,
        handletextpad=0.32,
        columnspacing=1.0,
        borderpad=0.0,
        borderaxespad=0.0,
        labelcolor=INK_SEC,
    )

    gs_cols = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1, 0], wspace=0.11)
    records: list[dict[str, Any]] = []
    peaks: list[dict[str, Any]] = []
    y_bot, y_top = -0.55, n_rows - 0.45

    for c_idx, (scope, scope_lbl) in enumerate(THREE_EYE_SCOPES):
        sub_c = gridspec.GridSpecFromSubplotSpec(
            1, 3, subplot_spec=gs_cols[0, c_idx], width_ratios=[1.76, 0.48, 0.76], wspace=0.05
        )
        ax_p, ax_a, ax_n = (
            fig.add_subplot(sub_c[0, 0]),
            fig.add_subplot(sub_c[0, 1]),
            fig.add_subplot(sub_c[0, 2]),
        )
        for ax_t in (ax_a, ax_n):
            ax_t.set(xlim=(0.0, 1.0), ylim=(y_bot, y_top))
            ax_t.axis("off")
        ax_p.set(facecolor=SURFACE, xlim=(x_lo, x_hi), ylim=(y_bot, y_top))
        ax_p.axvline(0.50, color=COL_CHANCE_LINE, ls="--", lw=0.65, zorder=1.0)
        ax_p.set_title(scope_lbl, loc="left", fontsize=6.6, fontweight="bold", color=INK, pad=4.0)
        ax_a.text(
            0.50,
            1.015,
            "AUC",
            transform=ax_a.transAxes,
            fontsize=6.2,
            fontweight="bold",
            color=INK_SEC,
            ha="center",
            va="bottom",
            clip_on=False,
        )
        ax_n.text(
            0.50,
            1.015,
            "ADHD /\nnon-ADHD",
            transform=ax_n.transAxes,
            fontsize=6.2,
            fontweight="bold",
            color=INK_SEC,
            ha="center",
            va="bottom",
            linespacing=0.95,
            clip_on=False,
        )

        for r_idx, spec in enumerate(row_specs):
            y_base = float(n_rows - 1 - r_idx)
            if r_idx < n_rows - 1:
                for ax_i in (ax_p, ax_a, ax_n):
                    ax_i.axhline(y_base - 0.50, color=COL_DIVIDER, lw=0.45, zorder=0.5)
            items = cells[(r_idx, scope)]
            if not items:
                ax_p.text(
                    0.5 * (x_lo + x_hi),
                    y_base,
                    "not run",
                    fontsize=6.0,
                    color=INK_SEC,
                    style="italic",
                    ha="center",
                    va="center",
                )
                ax_a.text(
                    0.50, y_base, "\u2014", fontsize=6.0, color=INK_SEC, ha="center", va="center"
                )
                ax_n.text(
                    0.50, y_base, "\u2014", fontsize=6.0, color=INK_SEC, ha="center", va="center"
                )
                continue
            for dy, is_mat, kind, s_name, summary, chance in items:
                rec, peak = _draw_series_point(
                    (ax_p, ax_a, ax_n),
                    y_base + dy,
                    spec,
                    (c_idx, scope, scope_lbl),
                    (is_mat, kind, s_name, summary, chance),
                    show_fair=show_fair,
                    source_file=source_file,
                )
                records.append(rec)
                if peak is not None:
                    peaks.append(peak)

        ax_p.set_xticks(xticks)
        ax_p.set_xticklabels([f"{v:.1f}" for v in xticks], fontsize=6.0, color=INK)
        ax_p.tick_params(axis="x", length=2.0, width=0.55, pad=1.6, colors=INK)
        for sp in ("top", "right", "left"):
            ax_p.spines[sp].set_visible(False)
        ax_p.spines["bottom"].set(linewidth=0.55, color=INK_SEC)
        if c_idx == 0:
            ax_p.set_yticks([float(n_rows - 1 - i) for i in range(n_rows)])
            ax_p.set_yticklabels([str(r["label"]) for r in row_specs], fontsize=6.4, color=INK)
            ax_p.tick_params(axis="y", length=0.0, pad=3.5)
            ax_p.annotate(
                "Chance",
                xy=(0.50, 0.0),
                xycoords=("data", "axes fraction"),
                xytext=(0.0, -13.5),
                textcoords="offset points",
                fontsize=6.0,
                color=INK_SEC,
                ha="center",
                va="top",
                annotation_clip=False,
            )
        else:
            ax_p.set_yticks([])
        if c_idx == 1:
            ax_p.set_xlabel("AUC per child", fontsize=6.2, color=INK, labelpad=2.2)

    return records, peaks
