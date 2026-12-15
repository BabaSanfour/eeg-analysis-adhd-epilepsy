"""Mirrored per-child model score histograms for comorbidity groups."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec
from sklearn.metrics import roc_auc_score

from eeg_adhd_epilepsy.viz.decoding_style import (
    COL_NON_ADHD_DIAG,
    COMORBIDITY_ROW_SPECS,
    INK,
    INK_SEC,
    PANEL_TITLE_PAD_PT,
    SURFACE,
)

__all__ = ["draw_child_histograms_panel"]


def draw_child_histograms_panel(
    fig: Figure,
    subspec: SubplotSpec,
    distributions: Mapping[str, Mapping[str, Any]],
    score_rows: Sequence[Mapping[str, Any]],
    *,
    title_x: float = 0.0,
    n_bins: int = 12,
) -> list[dict[str, Any]]:
    """Draw mirrored per-child score histograms for the five comorbidity groups."""
    score_df = pd.DataFrame(score_rows)
    desc_df = score_df.loc[score_df["kind"] == "descriptors"]

    items: list[dict[str, Any]] = []
    for spec in COMORBIDITY_ROW_SPECS:
        gkey, cohort = str(spec["group_key"]), str(spec["cohort"])
        grp_cells = desc_df.loc[desc_df["cohort"] == cohort]
        pool = (
            grp_cells.loc[grp_cells["above_chance"]]
            if grp_cells["above_chance"].any()
            else grp_cells
        )
        best_cell = pool.loc[pool["highest_auc"].idxmax()]

        dist = distributions[gkey]
        y = np.asarray(dist["labels"], dtype=int)
        sc = np.asarray(dist["scores"], dtype=float)
        ok = np.isfinite(sc) & np.isin(y, [0, 1])
        s_neg, s_pos = sc[ok & (y == 0)], sc[ok & (y == 1)]
        thr = float(np.quantile(s_neg, 0.80, method="higher"))
        items.append(
            {
                "spec": spec,
                "dist": dist,
                "above": bool(best_cell["above_chance"]),
                "s_neg": s_neg,
                "s_pos": s_pos,
                "thr": thr,
                "cleared_pct": 100.0 * float(np.mean(s_neg <= thr)),
                "flagged_pct": 100.0 * float(np.mean(s_pos > thr)),
                "auc": float(roc_auc_score(y[ok], sc[ok])),
            }
        )

    cat = np.concatenate([np.concatenate([it["s_neg"], it["s_pos"]]) for it in items])
    lo_x = float(np.floor(np.percentile(cat, 0.5) * 20.0) / 20.0)
    hi_x = float(np.ceil(np.percentile(cat, 99.5) * 20.0) / 20.0)
    bins = np.linspace(lo_x, hi_x, n_bins + 1)
    bw, centers = float(bins[1] - bins[0]), 0.5 * (bins[:-1] + bins[1:])

    max_pct = 0.0
    for it in items:
        it["p_pos"] = 100.0 * np.histogram(it["s_pos"], bins=bins)[0] / max(1, len(it["s_pos"]))
        it["p_neg"] = 100.0 * np.histogram(it["s_neg"], bins=bins)[0] / max(1, len(it["s_neg"]))
        max_pct = max(max_pct, float(it["p_pos"].max()), float(it["p_neg"].max()))

    y_half = max(12.0, max_pct * 1.15)
    step = 10 if y_half <= 28 else (15 if y_half <= 42 else 20)
    top_t = max(step, int(math.floor((max_pct * 1.02) / step) * step))
    yticks = [-top_t, 0, top_t]
    t_lo, t_hi = round(lo_x + 0.1 * (hi_x - lo_x), 1), round(hi_x - 0.1 * (hi_x - lo_x), 1)
    xticks = sorted({t_lo, round(0.5 * (t_lo + t_hi), 1), t_hi})

    ax_title = fig.add_subplot(subspec)
    ax_title.axis("off")
    ax_title.set_facecolor("none")
    ax_title.set_title(
        "d   Scores of individual children",
        loc="left",
        fontsize=7.2,
        fontweight="bold",
        color=INK,
        pad=PANEL_TITLE_PAD_PT,
    ).set_x(title_x)

    n_cols = len(items)
    gs = gridspec.GridSpecFromSubplotSpec(
        2,
        n_cols,
        subplot_spec=subspec,
        height_ratios=[0.285, 0.715],
        width_ratios=[1.0, 1.0, 1.0, 1.0, 1.12],
        hspace=0.06,
        wspace=0.16,
    )

    records: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        spec, dist, above = it["spec"], it["dist"], it["above"]
        ax_h = fig.add_subplot(gs[0, idx])
        ax_h.axis("off")
        ax_h.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        grp_lines = str(spec["label"]).split("\n")
        hdr_col = INK if above else INK_SEC
        if len(grp_lines) >= 2:
            lines = [
                (0.90, grp_lines[0], "bold", hdr_col),
                (0.65, grp_lines[1], "bold", hdr_col),
                (0.40, str(dist["cell_label"]), "normal", INK_SEC),
            ]
        else:
            match_lbl = "matched" if dist["matched"] else "not matched"
            lines = [
                (0.90, grp_lines[0], "bold", hdr_col),
                (0.65, f"{dist['scope_label']},", "normal", INK_SEC),
                (0.40, match_lbl, "normal", INK_SEC),
            ]
        lines.append(
            (
                0.13,
                f"{round(it['flagged_pct']):d}% flagged" if above else "not above chance",
                "bold",
                str(spec["color"]) if above else "#6B7280",
            )
        )
        for y_l, txt, fw, col in lines:
            ax_h.text(
                0.50,
                y_l,
                txt,
                fontsize=6.0,
                fontweight=fw,
                color=col,
                ha="center",
                va="center",
                clip_on=False,
            )

        ax = fig.add_subplot(gs[1, idx])
        ax.set(facecolor=SURFACE, xlim=(lo_x, hi_x), ylim=(-y_half, y_half))
        ax.bar(
            centers,
            it["p_pos"],
            width=bw * 0.90,
            color=str(spec["color"]) if above else "#8C9099",
            edgecolor=INK if above else "#4B5563",
            linewidth=0.30,
            zorder=2.5,
        )
        ax.bar(
            centers,
            -it["p_neg"],
            width=bw * 0.90,
            color="#D5D8DD",
            edgecolor=COL_NON_ADHD_DIAG,
            linewidth=0.30,
            zorder=2.5,
        )
        ax.axhline(0.0, color=INK, lw=0.55, zorder=3.0)
        ax.axvline(it["thr"], color=INK if above else "#8C9099", ls="--", lw=0.80, zorder=4.0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set(linewidth=0.55, color=INK_SEC)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{v:.1f}" for v in xticks], fontsize=6.0, color=INK_SEC)
        ax.tick_params(axis="x", length=1.8, width=0.5, pad=1.4)
        if idx == 0:
            ax.spines["left"].set(linewidth=0.55, color=INK_SEC)
            ax.set_yticks(yticks)
            ax.set_yticklabels([str(abs(v)) for v in yticks], fontsize=6.0, color=INK)
            ax.tick_params(axis="y", length=1.8, width=0.5, pad=1.4)
            ax.set_ylabel(
                "% of children\n(ADHD above,\nnon-ADHD below)",
                fontsize=6.0,
                color=INK,
                labelpad=2.2,
                linespacing=1.02,
            )
        else:
            ax.spines["left"].set_visible(False)
            ax.set_yticks([])
        if idx == n_cols // 2:
            ax.set_xlabel(
                "Model score (towards ADHD \u2192)", fontsize=6.2, color=INK, labelpad=2.2
            )

        records.append(
            {
                "panel": "d",
                "subpanel": f"d{idx + 1}",
                "group_key": spec["group_key"],
                "cohort": spec["cohort"],
                "scope": dist["scope"],
                "matched": bool(dist["matched"]),
                "above_chance": above,
                "n_adhd": int(len(it["s_pos"])),
                "n_non_adhd": int(len(it["s_neg"])),
                "auc": round(it["auc"], 6),
                "threshold_at_80_non_adhd": round(it["thr"], 6),
                "actual_non_adhd_cleared_pct": round(it["cleared_pct"], 4),
                "pct_adhd_flagged": round(it["flagged_pct"], 4),
                "source_file": dist["source_file"],
            }
        )
    return records
