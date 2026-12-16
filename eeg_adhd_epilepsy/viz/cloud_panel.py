"""Cloud panel reading directly from ``analysis_summaries`` and ``chance_summary``."""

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

_CLOUD_KW: dict[str, Any] = {"s": 2.2, "lw": 0.0, "rasterized": True}
_PEAK_KW: dict[str, Any] = {"s": 22.0, "ec": INK, "lw": 0.70, "zorder": 5.2}


def _draw_peaks(ax: Axes, chance_df: pd.DataFrame, peaks_cfg: Mapping[str, Any]) -> None:
    m_desc = chance_df.loc[chance_df["matched"].astype(bool) & (chance_df["kind"] == "descriptors")]
    scopes = [
        s[0]
        for s in peaks_cfg.get("scopes", (("EC_baseline", ""), ("EO_baseline", ""), ("pooled", "")))
    ]
    for spec in peaks_cfg["rows"]:
        m = (m_desc["cohort"] == str(spec.get("cohort"))) & (
            m_desc["target"] == str(spec["target"])
        )
        sub = m_desc.loc[m & m_desc["scope"].isin(scopes)]
        if not sub.empty:
            ax.scatter(
                sub["n_children_best"],
                sub["highest_auc"],
                fc=resolve_color(str(spec["color"])),
                **_PEAK_KW,
            )


def draw_cloud_panel(
    ax: Axes,
    panel_cfg: Mapping[str, Any],
    summaries: pd.DataFrame,
    chance_df: pd.DataFrame | None = None,
    peaks_cfg: Mapping[str, Any] | None = None,
    *,
    title_x: float = 0.0,
) -> None:
    """Draw precomputed decoding cloud points, guessing curves, and matched peaks."""
    m_tgt = summaries["target"] == str(panel_cfg["target"])
    m_kind = summaries["kind"] == str(panel_cfg.get("kind", "descriptors"))
    desc = summaries.loc[m_tgt & m_kind, ["cohort", "n_children", "child_auc", "guessing_position"]]
    desc = desc.dropna()
    inside = desc.loc[desc["guessing_position"] == "inside"]
    if not inside.empty:
        ax.scatter(
            inside["n_children"],
            inside["child_auc"],
            c=COL_CLOUD_INSIDE,
            alpha=0.08,
            zorder=1.8,
            **_CLOUD_KW,
        )
    seed = int(panel_cfg.get("rng_seed", 20261214))
    outside = desc.loc[desc["guessing_position"] != "inside"].sample(frac=1.0, random_state=seed)
    if not outside.empty:
        cg: Mapping[str, Mapping[str, str]] = panel_cfg["cohort_groups"]
        cols = [
            next(
                (resolve_color(str(s["color"])) for f, s in cg.items() if f in str(c)), COL_MID_GREY
            )
            for c in outside["cohort"]
        ]
        ax.scatter(
            outside["n_children"], outside["child_auc"], c=cols, alpha=0.35, zorder=2.3, **_CLOUD_KW
        )

    n_min = max(12.0, float(desc["n_children"].min()) * 0.90)
    n_max = float(desc["n_children"].max()) * 1.12
    x_grid = np.geomspace(n_min, n_max, 260)
    g_lo, g_hi = guessing_bounds_auc(x_grid)
    ax.plot(x_grid, g_hi, color=COL_GUESS_CURVE, lw=0.75, ls="--", zorder=3.2)
    ax.plot(x_grid, g_lo, color=COL_GUESS_CURVE, lw=0.75, ls="--", zorder=3.2)
    ax.axhline(0.50, color=COL_SLATE, lw=0.65, ls=":", zorder=3.0)
    if chance_df is not None and peaks_cfg is not None:
        _draw_peaks(ax, chance_df, peaks_cfg)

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
    pad_kw = {"pad": float(panel_cfg["title_pad"])} if "title_pad" in panel_cfg else {}
    ax.set_title(str(panel_cfg["title"]), loc="left", x=title_x, **pad_kw)
