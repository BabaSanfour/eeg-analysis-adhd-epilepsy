"""Generic cloud panel reading directly from ``analysis_summaries`` and ``chance_summary``."""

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


def _draw_peaks(ax: Axes, chance_df: pd.DataFrame, peaks_cfg: Mapping[str, Any]) -> None:
    desc = chance_df.loc[chance_df["kind"] == "descriptors"]
    if "search_variant" in desc.columns and (desc["search_variant"] == "all").any():
        desc = desc.loc[desc["search_variant"] == "all"]
    include_unmatched = bool(peaks_cfg.get("include_unmatched_peaks", False))
    scopes = [
        s[0]
        for s in peaks_cfg.get("scopes", (("EC_baseline", ""), ("EO_baseline", ""), ("pooled", "")))
    ]
    for spec in peaks_cfg["rows"]:
        m = (
            (desc["cohort"] == str(spec.get("cohort")))
            & (desc["target"] == str(spec["target"]))
            & desc["scope"].isin(scopes)
        )
        matched_rows = desc.loc[m & desc["matched"].astype(bool)]
        col = resolve_color(str(spec["color"]))
        if not matched_rows.empty:
            lw = 0.75 if include_unmatched else 0.70
            z = 5.4 if include_unmatched else 5.2
            ax.scatter(
                matched_rows["n_children_best"],
                matched_rows["highest_auc"],
                s=22.0,
                fc=col,
                ec=INK,
                lw=lw,
                zorder=z,
            )
        if include_unmatched:
            unm_rows = desc.loc[m & (~desc["matched"].astype(bool))]
            if not unm_rows.empty:
                ax.scatter(
                    unm_rows["n_children_best"],
                    unm_rows["highest_auc"],
                    s=22.0,
                    fc=SURFACE,
                    ec=col,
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
    m_tgt = summaries["target"] == str(panel_cfg["target"])
    m_kind = summaries["kind"] == str(panel_cfg.get("kind", "descriptors"))
    cols = ["cohort", "n_children", "child_auc"]
    if "guessing_position" in summaries.columns:
        cols.append("guessing_position")
    desc = summaries.loc[m_tgt & m_kind, cols].dropna(subset=["cohort", "n_children", "child_auc"])

    curve_key = panel_cfg.get("null_curve_key")
    curve = None
    if curve_key is not None:
        if null_curves is None or str(curve_key) not in null_curves:
            raise KeyError(
                f"Missing null curve {curve_key!r} for cloud panel {panel_cfg.get('id', '')!r}."
            )
        curve = null_curves[str(curve_key)]
    if curve is not None or "guessing_position" not in desc.columns:
        pos_vals = classify_curve_position(
            desc["n_children"].to_numpy(float),
            desc["child_auc"].to_numpy(float),
            curve=curve,
        )
        desc = desc.assign(guessing_position=pos_vals)

    msize = float(panel_cfg.get("marker_size", 2.2))
    cloud_kw: dict[str, Any] = {"s": msize, "lw": 0.0, "rasterized": True}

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
    seed = int(panel_cfg.get("rng_seed", 20261214))
    outside = desc.loc[desc["guessing_position"] != "inside"].sample(frac=1.0, random_state=seed)
    if not outside.empty:
        cg: Mapping[str, Mapping[str, str]] = panel_cfg["cohort_groups"]
        point_cols = [
            next(
                (resolve_color(str(s["color"])) for f, s in cg.items() if f in str(c)),
                COL_MID_GREY,
            )
            for c in outside["cohort"]
        ]
        ax.scatter(
            outside["n_children"],
            outside["child_auc"],
            c=point_cols,
            alpha=0.35,
            zorder=2.3,
            **cloud_kw,
        )

    if "xlim" in panel_cfg and panel_cfg["xlim"] is not None:
        n_min, n_max = float(panel_cfg["xlim"][0]), float(panel_cfg["xlim"][1])
    else:
        n_min = max(12.0, float(desc["n_children"].min()) * 0.90)
        n_max = float(desc["n_children"].max()) * 1.12
    x_grid = np.geomspace(n_min, n_max, int(panel_cfg.get("curve_points", 260)))
    if curve is not None:
        g_lo, g_hi = eval_log_interp_bounds(
            x_grid, curve["grid_n"], curve["grid_lo"], curve["grid_hi"]
        )
    else:
        g_lo, g_hi = guessing_bounds_auc(x_grid)
    ax.plot(x_grid, g_hi, color=COL_GUESS_CURVE, lw=0.75, ls="--", zorder=3.2)
    ax.plot(x_grid, g_lo, color=COL_GUESS_CURVE, lw=0.75, ls="--", zorder=3.2)
    ax.axhline(0.50, color=COL_SLATE, lw=0.65, ls=":", zorder=3.0)

    if chance_df is not None and peaks_cfg is not None:
        eff_peaks = {
            **peaks_cfg,
            "include_unmatched_peaks": bool(
                panel_cfg.get(
                    "include_unmatched_peaks", peaks_cfg.get("include_unmatched_peaks", False)
                )
            ),
        }
        _draw_peaks(ax, chance_df, eff_peaks)

    if "xticks" in panel_cfg and panel_cfg["xticks"] is not None:
        ticks_x = [int(t) if float(t).is_integer() else float(t) for t in panel_cfg["xticks"]]
    else:
        ticks_x = [t for t in (20, 50, 100, 200, 500, 900) if n_min * 0.95 <= t <= n_max * 1.05]
    if "ylim" in panel_cfg and panel_cfg["ylim"] is not None:
        y_lo, y_hi = float(panel_cfg["ylim"][0]), float(panel_cfg["ylim"][1])
    else:
        y_lo, y_hi = 0.15, 0.95
    yticks = [float(y) for y in panel_cfg.get("yticks", [0.2, 0.35, 0.5, 0.65, 0.8, 0.95])]
    ax.set(xscale="log", xlim=(n_min, n_max), ylim=(y_lo, y_hi), xticks=ticks_x, yticks=yticks)
    ax.set_xticklabels([str(t) for t in ticks_x], fontsize=font_pt("tick"), color=INK)
    ax.minorticks_off()
    lbl_role = str(panel_cfg.get("axis_label_role", "label"))
    if bool(panel_cfg.get("show_ylabel", True)):
        ax.set_yticklabels([f"{v:.2f}" for v in yticks], fontsize=font_pt("tick"), color=INK)
        ax.set_ylabel(
            str(panel_cfg.get("ylabel", "AUC per child")),
            fontsize=font_pt(lbl_role),
            color=INK,
            labelpad=2.2,
        )
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=2.0, width=0.55, colors=INK)
    ax.set_xlabel(
        str(panel_cfg.get("xlabel", "Number of children (log scale)")),
        fontsize=font_pt(lbl_role),
        color=INK,
        labelpad=2.2,
    )
    pad_kw = {"pad": float(panel_cfg["title_pad"])} if "title_pad" in panel_cfg else {}
    ax.set_title(str(panel_cfg["title"]), loc="left", x=title_x, **pad_kw)
