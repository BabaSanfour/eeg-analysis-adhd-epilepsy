"""Cloud panel reading directly from ``analysis_summaries`` and ``chance_summary``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
    COL_SLATE,
    INK,
    SURFACE,
    font_pt,
    resolve_color,
)

__all__ = ["draw_cloud_panel", "select_cloud_rows"]

_CLOUD_KW: dict[str, Any] = {"s": 2.2, "lw": 0.0, "rasterized": True}
_PEAK_KW: dict[str, Any] = {"s": 22.0, "ec": INK, "lw": 0.70, "zorder": 5.2}


def _draw_peaks(
    ax: Axes, chance_df: pd.DataFrame, peaks_cfg: Mapping[str, Any], *, kind: str, inc_unm: bool
) -> None:
    p_df = chance_df.loc[
        (chance_df["kind"] == kind) & (chance_df["search_variant"].astype(str) == "all")
    ]
    scopes = [str(s) for s in peaks_cfg["scopes"]]
    for spec in peaks_cfg["rows"]:
        col = resolve_color(str(spec["color"]))
        m = (
            (p_df["cohort"] == str(spec["cohort"]))
            & (p_df["target"] == str(spec["target"]))
            & p_df["scope"].isin(scopes)
        )
        if not (sub_m := p_df.loc[m & p_df["matched"].astype(bool)]).empty:
            kw = {**_PEAK_KW, "lw": 0.75, "zorder": 5.4} if inc_unm else _PEAK_KW
            ax.scatter(sub_m["n_children_best"], sub_m["highest_auc"], fc=col, **kw)
        if inc_unm and not (sub_u := p_df.loc[m & (~p_df["matched"].astype(bool))]).empty:
            ukw = dict(s=22.0, fc=SURFACE, ec=col, lw=1.15, zorder=5.1)
            ax.scatter(sub_u["n_children_best"], sub_u["highest_auc"], **ukw)


def select_cloud_rows(
    summaries: pd.DataFrame,
    *,
    targets: Sequence[str],
    kind: str,
    cohort_prefixes: Sequence[str] = (),
    min_children: float | None = None,
    max_dropped_rows: int = 0,
    curve: Mapping[str, Any] | None = None,
    label: str = "cloud",
) -> tuple[pd.DataFrame, int, int]:
    """Select, validate, and classify cloud rows shared by plot rendering and numbers CSV."""
    tgt_list = [str(t) for t in targets]
    mask = summaries["target"].astype(str).isin(tgt_list) & (summaries["kind"] == str(kind))
    prefixes = tuple(str(p) for p in cohort_prefixes)
    if prefixes:
        mask &= summaries["cohort"].astype(str).str.startswith(prefixes)
    raw = summaries.loc[mask, ["cohort", "n_children", "child_auc", "guessing_position"]]
    req_cols = ["cohort", "n_children", "child_auc"] + (
        [] if curve is not None else ["guessing_position"]
    )
    valid = raw[req_cols].notna().all(axis=1)
    if (n_drop := int((~valid).sum())) > int(max_dropped_rows):
        raise ValueError(f"{label} dropped {n_drop} rows (max {int(max_dropped_rows)}).")
    desc = raw.loc[valid]
    n_lt = 0
    if min_children is not None:
        n_lt = int((desc["n_children"] < float(min_children)).sum())
        desc = desc.loc[desc["n_children"] >= float(min_children)]
    if curve is not None:
        desc = desc.assign(
            guessing_position=classify_curve_position(
                desc["n_children"].to_numpy(float), desc["child_auc"].to_numpy(float), curve=curve
            )
        )
    return desc, n_drop, n_lt


def draw_cloud_panel(
    ax: Axes,
    panel_cfg: Mapping[str, Any],
    summaries: pd.DataFrame,
    chance_df: pd.DataFrame | None = None,
    peaks_cfg: Sequence[Mapping[str, Any]] | None = None,
    *,
    title_x: float = 0.0,
    null_curves: Mapping[str, Any] | None = None,
) -> None:
    """Draw precomputed decoding cloud points, guessing curves, and matched peaks."""
    targets, kind = [str(t) for t in panel_cfg["targets"]], str(panel_cfg["kind"])
    ck = panel_cfg["null_curve_key"]
    curve = null_curves[str(ck)] if ck is not None else None  # type: ignore[index]
    desc, _, _ = select_cloud_rows(
        summaries,
        targets=targets,
        kind=kind,
        cohort_prefixes=panel_cfg["cohort_prefixes"],
        min_children=panel_cfg["min_children"],
        max_dropped_rows=int(panel_cfg["max_dropped_rows"]),
        curve=curve,
        label=f"Cloud panel ({targets}, {kind})",
    )

    cloud_kw = {**_CLOUD_KW, "s": float(panel_cfg["marker_size"])}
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
    outside = desc.loc[desc["guessing_position"] != "inside"].sample(
        frac=1.0, random_state=int(panel_cfg["rng_seed"])
    )
    if not outside.empty:
        cg: Mapping[str, str] = panel_cfg["cohort_groups"]
        c_list: list[str] = []
        for c_val in outside["cohort"]:
            cs = str(c_val)
            matched_col = next(
                (resolve_color(str(col)) for pfx, col in cg.items() if cs.startswith(pfx)),
                None,
            )
            if matched_col is None:
                raise ValueError(f"Unclassified cohort in cloud panel: {cs!r}.")
            c_list.append(matched_col)
        ax.scatter(
            outside["n_children"],
            outside["child_auc"],
            c=c_list,
            alpha=0.35,
            zorder=2.3,
            **cloud_kw,
        )

    xlim = panel_cfg["xlim"]
    n_min = (
        float(xlim[0]) if xlim is not None else max(12.0, float(desc["n_children"].min()) * 0.90)
    )
    n_max = float(xlim[1]) if xlim is not None else float(desc["n_children"].max()) * 1.12
    x_grid = np.geomspace(n_min, n_max, int(panel_cfg["curve_points"]))
    g_lo, g_hi = (
        eval_log_interp_bounds(x_grid, curve["grid_n"], curve["grid_lo"], curve["grid_hi"])
        if curve is not None
        else guessing_bounds_auc(x_grid)
    )
    for g in (g_hi, g_lo):
        ax.plot(x_grid, g, color=COL_GUESS_CURVE, lw=0.75, ls="--", zorder=3.2)
    ax.axhline(0.50, color=COL_SLATE, lw=0.65, ls=":", zorder=3.0)
    if chance_df is not None and peaks_cfg:
        inc_unm = bool(panel_cfg["include_unmatched_peaks"])
        for p_spec in peaks_cfg:
            _draw_peaks(ax, chance_df, p_spec, kind=kind, inc_unm=inc_unm)

    ticks_x = [int(t) if float(t).is_integer() else float(t) for t in panel_cfg["xticks"]]
    ylim, yticks = panel_cfg["ylim"], [float(y) for y in panel_cfg["yticks"]]
    ax.set(
        xscale="log",
        xlim=(n_min, n_max),
        ylim=(float(ylim[0]), float(ylim[1])),
        xticks=ticks_x,
        yticks=yticks,
    )
    ax.set_xticklabels([str(t) for t in ticks_x], fontsize=font_pt("tick"), color=INK)
    ax.minorticks_off()
    lbl_pt = font_pt(str(panel_cfg["axis_label_role"]))
    if panel_cfg["show_ylabel"]:
        ax.set_yticklabels([f"{v:.2f}" for v in yticks], fontsize=font_pt("tick"), color=INK)
        ax.set_ylabel(str(panel_cfg["ylabel"]), fontsize=lbl_pt, color=INK, labelpad=2.2)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=2.0, width=0.55, colors=INK)
    ax.set_xlabel(str(panel_cfg["xlabel"]), fontsize=lbl_pt, color=INK, labelpad=2.2)
    ax.set_title(str(panel_cfg["title"]), loc="left", x=title_x, pad=float(panel_cfg["title_pad"]))
