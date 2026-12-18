"""Cloud panel reading directly from ``analysis_summaries`` and ``chance_summary``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from eeg_adhd_epilepsy.analysis.decoding_summary import (
    classify_curve_position,
    eval_log_interp_bounds,
    guessing_bounds_auc,
)
from eeg_adhd_epilepsy.utils.artifacts import require_columns, require_key
from eeg_adhd_epilepsy.viz.decoding_style import (
    COL_CLOUD_INSIDE,
    COL_GUESS_CURVE,
    COL_MID_GREY,
    COL_SLATE,
    INK,
    SURFACE,
    font_pt,
    resolve_color,
)

__all__ = ["draw_cloud_panel"]


_CLOUD_KW: dict[str, Any] = {"lw": 0.0, "rasterized": True}
_PEAK_KW: dict[str, Any] = {"s": 22.0, "ec": INK, "lw": 0.70, "zorder": 5.2}


def _draw_peaks(
    ax: Axes,
    chance_df: pd.DataFrame,
    peaks_cfg: Mapping[str, Any],
    *,
    kind: str,
    include_unmatched_peaks: bool,
) -> None:
    require_columns(
        chance_df,
        (
            "cohort",
            "target",
            "matched",
            "scope",
            "kind",
            "search_variant",
            "n_children_best",
            "highest_auc",
        ),
        "chance_summary",
    )
    desc = chance_df.loc[
        (chance_df["kind"] == kind) & (chance_df["search_variant"].astype(str) == "all")
    ]
    if desc.empty:
        raise ValueError(
            f"chance_summary has no {kind!r} rows with search_variant='all' for peaks."
        )
    raw_scopes = require_key(peaks_cfg, "scopes", "peaks_cfg")
    scopes = [s[0] if isinstance(s, (list, tuple)) else str(s) for s in raw_scopes]
    for spec in require_key(peaks_cfg, "rows", "peaks_cfg"):
        cohort = str(require_key(spec, "cohort", "peaks_row"))
        target = str(require_key(spec, "target", "peaks_row"))
        color = resolve_color(str(require_key(spec, "color", "peaks_row")))
        mask = (desc["cohort"] == cohort) & (desc["target"] == target) & desc["scope"].isin(scopes)
        matched_rows = desc.loc[mask & desc["matched"].astype(bool)]
        if not matched_rows.empty:
            kw = {**_PEAK_KW, "lw": 0.75, "zorder": 5.4} if include_unmatched_peaks else _PEAK_KW
            ax.scatter(matched_rows["n_children_best"], matched_rows["highest_auc"], fc=color, **kw)
        if include_unmatched_peaks:
            unmatched_rows = desc.loc[mask & (~desc["matched"].astype(bool))]
            if not unmatched_rows.empty:
                ax.scatter(
                    unmatched_rows["n_children_best"],
                    unmatched_rows["highest_auc"],
                    s=22.0,
                    fc=SURFACE,
                    ec=color,
                    lw=1.15,
                    zorder=5.1,
                )


def draw_cloud_panel(
    ax: Axes,
    panel_cfg: Mapping[str, Any],
    summaries: pd.DataFrame,
    chance_df: pd.DataFrame | None = None,
    peaks_cfg: Mapping[str, Any] | None = None,
    *,
    title_x: float = 0.0,
    null_curves: Mapping[str, Any] | None = None,
) -> None:
    """Draw precomputed decoding cloud points, guessing curves, and comparison peaks."""
    require_columns(
        summaries, ("cohort", "target", "kind", "n_children", "child_auc"), "analysis_summaries"
    )
    target = str(require_key(panel_cfg, "target", "cloud_panel"))
    kind = str(require_key(panel_cfg, "kind", "cloud_panel"))
    subset = summaries.loc[(summaries["target"] == target) & (summaries["kind"] == kind)]
    cols = ["cohort", "n_children", "child_auc"] + (
        ["guessing_position"] if "guessing_position" in summaries.columns else []
    )
    raw_desc = subset[cols]
    valid_mask = raw_desc[["cohort", "n_children", "child_auc"]].notna().all(axis=1)
    n_dropped = int((~valid_mask).sum())
    max_dropped = int(require_key(panel_cfg, "max_dropped_rows", "cloud_panel"))
    if n_dropped > max_dropped:
        raise ValueError(
            f"Cloud panel ({target}, {kind}) dropped {n_dropped} incomplete rows "
            f"(max {max_dropped})."
        )
    desc = raw_desc.loc[valid_mask]
    if desc.empty:
        raise ValueError(f"Cloud panel ({target}, {kind}) has no rows to plot.")

    curve_key = panel_cfg.get("null_curve_key")
    if curve_key is not None:
        if null_curves is None or str(curve_key) not in null_curves:
            raise KeyError(f"Missing required null_curves entry {curve_key!r} for cloud panel.")
        curve = null_curves[str(curve_key)]
    else:
        curve = None
    if curve is not None or "guessing_position" not in desc.columns:
        pos = classify_curve_position(
            desc["n_children"].to_numpy(float), desc["child_auc"].to_numpy(float), curve=curve
        )
        desc = desc.assign(guessing_position=pos)

    marker_size = float(require_key(panel_cfg, "marker_size", "cloud_panel"))
    cloud_kw = {**_CLOUD_KW, "s": marker_size}
    inside = desc.loc[desc["guessing_position"] == "inside"]
    if not inside.empty:
        ax.scatter(
            inside["n_children"],
            inside["child_auc"],
            c=COL_CLOUD_INSIDE,
            alpha=0.08,
            zorder=1.8,
            **cloud_kw,
        )
    seed = int(require_key(panel_cfg, "rng_seed", "cloud_panel"))
    outside = desc.loc[desc["guessing_position"] != "inside"].sample(frac=1.0, random_state=seed)
    if not outside.empty:
        cohort_groups: Mapping[str, Mapping[str, str]] = require_key(
            panel_cfg, "cohort_groups", "cloud_panel"
        )
        point_colors = [
            next(
                (
                    resolve_color(str(spec["color"]))
                    for frag, spec in cohort_groups.items()
                    if frag in str(coh)
                ),
                COL_MID_GREY,
            )
            for coh in outside["cohort"]
        ]
        ax.scatter(
            outside["n_children"],
            outside["child_auc"],
            c=point_colors,
            alpha=0.35,
            zorder=2.3,
            **cloud_kw,
        )

    xlim_cfg = panel_cfg.get("xlim")
    if xlim_cfg is not None:
        n_min, n_max = float(xlim_cfg[0]), float(xlim_cfg[1])
    else:
        n_min = max(12.0, float(desc["n_children"].min()) * 0.90)
        n_max = float(desc["n_children"].max()) * 1.12

    curve_points = int(require_key(panel_cfg, "curve_points", "cloud_panel"))
    x_grid = np.geomspace(n_min, n_max, curve_points)
    g_lo, g_hi = (
        eval_log_interp_bounds(x_grid, curve["grid_n"], curve["grid_lo"], curve["grid_hi"])
        if curve is not None
        else guessing_bounds_auc(x_grid)
    )
    ax.plot(x_grid, g_hi, color=COL_GUESS_CURVE, lw=0.75, ls="--", zorder=3.2)
    ax.plot(x_grid, g_lo, color=COL_GUESS_CURVE, lw=0.75, ls="--", zorder=3.2)
    ax.axhline(0.50, color=COL_SLATE, lw=0.65, ls=":", zorder=3.0)

    if peaks_cfg is not None:
        if chance_df is None:
            raise ValueError("chance_df is required when peaks_from_panel is set.")
        _draw_peaks(
            ax,
            chance_df,
            peaks_cfg,
            kind=kind,
            include_unmatched_peaks=bool(
                require_key(panel_cfg, "include_unmatched_peaks", "cloud_panel")
            ),
        )

    xticks_cfg = panel_cfg.get("xticks")
    ticks_x = (
        [int(t) if float(t).is_integer() else float(t) for t in xticks_cfg]
        if xticks_cfg is not None
        else [t for t in (20, 50, 100, 200, 500, 900) if n_min * 0.95 <= t <= n_max * 1.05]
    )
    ylim_cfg = require_key(panel_cfg, "ylim", "cloud_panel")
    y_lo, y_hi = float(ylim_cfg[0]), float(ylim_cfg[1])
    yticks = [float(y) for y in require_key(panel_cfg, "yticks", "cloud_panel")]
    ax.set(xscale="log", xlim=(n_min, n_max), ylim=(y_lo, y_hi), xticks=ticks_x, yticks=yticks)
    ax.set_xticklabels([str(t) for t in ticks_x], fontsize=font_pt("tick"), color=INK)
    ax.minorticks_off()
    lbl_pt = font_pt(str(require_key(panel_cfg, "axis_label_role", "cloud_panel")))
    if bool(require_key(panel_cfg, "show_ylabel", "cloud_panel")):
        ax.set_yticklabels([f"{v:.2f}" for v in yticks], fontsize=font_pt("tick"), color=INK)
        ax.set_ylabel(
            str(require_key(panel_cfg, "ylabel", "cloud_panel")),
            fontsize=lbl_pt,
            color=INK,
            labelpad=2.2,
        )
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=2.0, width=0.55, colors=INK)
    ax.set_xlabel(
        str(require_key(panel_cfg, "xlabel", "cloud_panel")),
        fontsize=lbl_pt,
        color=INK,
        labelpad=2.2,
    )
    title_pad = panel_cfg.get("title_pad")
    pad_kw = {"pad": float(title_pad)} if title_pad is not None else {}
    ax.set_title(
        str(require_key(panel_cfg, "title", "cloud_panel")), loc="left", x=title_x, **pad_kw
    )
