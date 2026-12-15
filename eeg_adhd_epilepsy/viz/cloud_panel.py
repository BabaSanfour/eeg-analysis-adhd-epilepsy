"""Cloud panel showing all descriptor decoding analyses against number of children."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from eeg_adhd_epilepsy.analysis.decoding_summary import guessing_bounds_auc
from eeg_adhd_epilepsy.viz.decoding_style import (
    COL_CHANCE_LINE,
    COL_CLOUD_INSIDE,
    COL_CLOUD_OUTSIDE_OTHER,
    COL_GUESS_CURVE,
    COMORBIDITY_COLORS,
    COMORBIDITY_LABELS,
    INK,
    PANEL_TITLE_PAD_PT,
    SURFACE,
    comorbidity_color_for_cohort,
    comorbidity_key_for_cohort,
)

__all__ = ["draw_cloud_panel"]

_GROUP_LABELS: dict[str, str] = {**COMORBIDITY_LABELS, "other_05_06": "Other subgroups (05/06)"}


def draw_cloud_panel(
    ax: Axes,
    summary_df: pd.DataFrame,
    matched_peaks: Sequence[Mapping[str, Any]],
    *,
    source_file: str = "",
    rng_seed: int = 20261214,
) -> list[dict[str, Any]]:
    """Draw the descriptor decoding cloud against child count and return summary records."""
    ax.set_facecolor(SURFACE)
    desc = (
        summary_df.loc[
            (summary_df["target"] == "med_adhd_vs_ctrl") & (summary_df["kind"] == "descriptors"),
            ["cohort", "n_children", "child_auc"],
        ]
        .dropna()
        .copy()
    )
    desc["group_key"] = desc["cohort"].map(comorbidity_key_for_cohort)
    desc["outside_color"] = desc["cohort"].map(
        lambda c: comorbidity_color_for_cohort(c, outside=True)
    )
    lo_all, hi_all = guessing_bounds_auc(desc["n_children"].to_numpy(dtype=float))
    aucs = desc["child_auc"].to_numpy(dtype=float)
    desc["position"] = np.where(aucs > hi_all, "above", np.where(aucs < lo_all, "below", "inside"))

    inside = desc.loc[desc["position"] == "inside"]
    if not inside.empty:
        ax.scatter(
            inside["n_children"],
            inside["child_auc"],
            s=2.2,
            c=COL_CLOUD_INSIDE,
            alpha=0.08,
            linewidths=0.0,
            rasterized=True,
            zorder=1.8,
        )
    outside = desc.loc[desc["position"] != "inside"].sample(frac=1.0, random_state=rng_seed)
    if not outside.empty:
        ax.scatter(
            outside["n_children"],
            outside["child_auc"],
            s=2.2,
            c=outside["outside_color"].tolist(),
            alpha=0.35,
            linewidths=0.0,
            rasterized=True,
            zorder=2.3,
        )

    n_min = max(12.0, float(desc["n_children"].min()) * 0.90)
    n_max = float(desc["n_children"].max()) * 1.12
    x_grid = np.geomspace(n_min, n_max, 260)
    g_lo, g_hi = guessing_bounds_auc(x_grid)
    ax.plot(x_grid, g_hi, color=COL_GUESS_CURVE, lw=0.75, ls="--", zorder=3.2)
    ax.plot(x_grid, g_lo, color=COL_GUESS_CURVE, lw=0.75, ls="--", zorder=3.2)
    ax.axhline(0.50, color=COL_CHANCE_LINE, lw=0.65, ls=":", zorder=3.0)
    for pk in matched_peaks:
        ax.scatter(
            [float(pk["n_children_best"])],
            [float(pk["highest_auc"])],
            s=22.0,
            marker="o",
            facecolor=pk["group_color"],
            edgecolor=INK,
            linewidths=0.70,
            zorder=5.2,
        )

    ticks_x = [t for t in (20, 50, 100, 200, 500, 900) if n_min * 0.95 <= t <= n_max * 1.05]
    ax.set(
        xscale="log",
        xlim=(n_min, n_max),
        ylim=(0.15, 0.95),
        xticks=ticks_x,
        yticks=[0.2, 0.35, 0.5, 0.65, 0.8, 0.95],
    )
    ax.set_xticklabels([str(t) for t in ticks_x], fontsize=6.0, color=INK)
    ax.set_yticklabels(["0.20", "0.35", "0.50", "0.65", "0.80", "0.95"], fontsize=6.0, color=INK)
    ax.minorticks_off()
    ax.set_xlabel("Number of children (log scale)", fontsize=6.2, color=INK, labelpad=2.2)
    ax.set_ylabel("AUC per child", fontsize=6.2, color=INK, labelpad=2.2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.55)
    ax.set_title(
        "e   All analyses by number of children",
        loc="left",
        fontsize=7.2,
        fontweight="bold",
        color=INK,
        pad=PANEL_TITLE_PAD_PT,
    )

    n_total = int(len(desc))
    n_in = int((desc["position"] == "inside").sum())
    n_hi = int((desc["position"] == "above").sum())
    n_lo = int((desc["position"] == "below").sum())
    n_oth = int((desc["group_key"] == "other_05_06").sum())
    rows: list[dict[str, Any]] = [
        {"panel": "e", "row_type": "summary", "metric": m, "value": v, "source_file": source_file}
        for m, v in (
            ("n_total_analyses", n_total),
            ("n_comorbidity_coloured_analyses", n_total - n_oth),
            ("n_other_05_06_grey_analyses", n_oth),
            ("n_inside_guessing", n_in),
            ("pct_inside_guessing", round(100.0 * n_in / max(1, n_total), 4)),
            ("n_above_upper_guessing", n_hi),
            ("pct_above_upper_guessing", round(100.0 * n_hi / max(1, n_total), 4)),
            ("n_below_lower_guessing", n_lo),
            ("pct_below_lower_guessing", round(100.0 * n_lo / max(1, n_total), 4)),
        )
    ]
    for gkey, glabel in _GROUP_LABELS.items():
        sub = desc.loc[desc["group_key"] == gkey]
        rows.append(
            {
                "panel": "e",
                "row_type": "cloud_group_counts",
                "metric": f"cloud_counts_{gkey}",
                "group_key": gkey,
                "group_label": glabel,
                "group_color": COMORBIDITY_COLORS.get(gkey, COL_CLOUD_OUTSIDE_OTHER),
                "value": int(len(sub)),
                "n_inside": int((sub["position"] == "inside").sum()),
                "n_above": int((sub["position"] == "above").sum()),
                "n_below": int((sub["position"] == "below").sum()),
                "source_file": source_file,
            }
        )
    for pk in matched_peaks:
        rows.append(
            {
                "panel": "e",
                "row_type": "peak",
                "metric": f"peak_{pk['cohort']}_{pk['scope']}",
                "group_label": pk["group_label"],
                "n_children_best": pk["n_children_best"],
                "value": pk["highest_auc"],
                "source_file": source_file,
            }
        )
    return rows
