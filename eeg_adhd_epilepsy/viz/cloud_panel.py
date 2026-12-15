"""Cloud panel showing precomputed analysis AUCs against number of children."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from eeg_adhd_epilepsy.analysis.decoding_summary import guessing_bounds_auc
from eeg_adhd_epilepsy.viz.decoding_style import (
    COL_CLOUD_INSIDE,
    COL_GUESS_CURVE,
    COL_MID_GREY,
    COL_SLATE,
    INK,
    resolve_color,
)

__all__ = ["draw_cloud_panel"]


def draw_cloud_panel(ax: Axes, panel_data: Mapping[str, Any]) -> None:
    """Draw precomputed decoding cloud points, guessing curves, and matched peaks."""
    desc: pd.DataFrame = panel_data["points"]
    key_to_color: Mapping[str, str] = panel_data["key_to_color"]
    rng_seed = int(panel_data.get("rng_seed", 20261214))

    inside = desc.loc[desc["guessing_position"] == "inside"]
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
    outside = desc.loc[desc["guessing_position"] != "inside"].sample(
        frac=1.0, random_state=rng_seed
    )
    if not outside.empty:
        colors = [
            resolve_color(key_to_color[k]) if k in key_to_color else COL_MID_GREY
            for k in outside["group_key"]
        ]
        ax.scatter(
            outside["n_children"],
            outside["child_auc"],
            s=2.2,
            c=colors,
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
    ax.axhline(0.50, color=COL_SLATE, lw=0.65, ls=":", zorder=3.0)
    for pk in panel_data.get("peaks", []):
        ax.scatter(
            [float(pk["n_children_best"])],
            [float(pk["highest_auc"])],
            s=22.0,
            marker="o",
            facecolor=resolve_color(str(pk["color"])),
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
    ax.set_xticklabels([str(t) for t in ticks_x], color=INK)
    ax.set_yticklabels(["0.20", "0.35", "0.50", "0.65", "0.80", "0.95"], color=INK)
    ax.minorticks_off()
    ax.set_xlabel("Number of children (log scale)", color=INK, labelpad=2.2)
    ax.set_ylabel("AUC per child", color=INK, labelpad=2.2)
    ax.set_title(str(panel_data["title"]), loc="left")
