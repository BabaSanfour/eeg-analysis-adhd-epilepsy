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
    COL_MID_GREY,
    COL_SLATE,
    INK,
    SURFACE,
    font_pt,
    resolve_color,
)

__all__ = ["draw_cloud_panel"]

_CLOUD_KW: dict[str, Any] = {"s": 2.2, "lw": 0.0, "rasterized": True}
_PEAK_KW: dict[str, Any] = {"s": 22.0, "ec": INK, "lw": 0.70, "zorder": 5.2}


def _draw_peaks(
    ax: Axes, chance_df: pd.DataFrame, peaks_cfg: Mapping[str, Any], *, kind: str, inc_unm: bool
) -> None:
    p_df = chance_df.loc[
        (chance_df["kind"] == kind) & (chance_df["search_variant"].astype(str) == "all")
    ]
    scopes = [s[0] if isinstance(s, (list, tuple)) else str(s) for s in peaks_cfg["scopes"]]
    for spec in peaks_cfg["rows"]:
        col = resolve_color(str(spec["color"]))
        m = (
            (p_df["cohort"] == str(spec["cohort"]))
            & (p_df["target"] == str(spec["target"]))
            & p_df["scope"].isin(scopes)
        )
        sub_m = p_df.loc[m & p_df["matched"].astype(bool)]
        if not sub_m.empty:
            kw = {**_PEAK_KW, "lw": 0.75, "zorder": 5.4} if inc_unm else _PEAK_KW
            ax.scatter(sub_m["n_children_best"], sub_m["highest_auc"], fc=col, **kw)
        if inc_unm and not (sub_u := p_df.loc[m & (~p_df["matched"].astype(bool))]).empty:
            ax.scatter(
                sub_u["n_children_best"],
                sub_u["highest_auc"],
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
    peaks_cfg: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    *,
    title_x: float = 0.0,
    null_curves: Mapping[str, Any] | None = None,
) -> None:
    """Draw precomputed decoding cloud points, guessing curves, and matched peaks."""
    targets = (
        [str(t) for t in panel_cfg["targets"]]
        if panel_cfg.get("targets") is not None
        else [str(panel_cfg["target"])]
    )
    kind = str(panel_cfg["kind"])
    mask = summaries["target"].astype(str).isin(targets) & (summaries["kind"] == kind)
    prefixes = tuple(str(p) for p in (panel_cfg.get("cohort_prefixes") or ()))
    if prefixes:
        mask &= summaries["cohort"].astype(str).str.startswith(prefixes)
    cols = ["cohort", "target", "n_children", "child_auc"] + (
        ["guessing_position"] if "guessing_position" in summaries.columns else []
    )
    raw = summaries.loc[mask, cols]
    valid = raw[["cohort", "n_children", "child_auc"]].notna().all(axis=1)
    n_drop, max_drop = int((~valid).sum()), int(panel_cfg["max_dropped_rows"])
    if n_drop > max_drop:
        raise ValueError(f"Cloud panel ({targets}, {kind}) dropped {n_drop} rows (max {max_drop}).")
    desc = raw.loc[valid]
    min_ch = panel_cfg.get("min_children")
    if min_ch is not None:
        desc = desc.loc[desc["n_children"] >= float(min_ch)]
    ck = panel_cfg.get("null_curve_key")
    curve = null_curves[str(ck)] if ck is not None else None  # type: ignore[index]
    if curve is not None or "guessing_position" not in desc.columns:
        pos = classify_curve_position(
            desc["n_children"].to_numpy(float), desc["child_auc"].to_numpy(float), curve=curve
        )
        desc = desc.assign(guessing_position=pos)

    cloud_kw = {**_CLOUD_KW, "s": float(panel_cfg.get("marker_size", 2.2)), "clip_on": True}
    inside = desc.loc[desc["guessing_position"] == "inside"]
    if not inside.empty:
        ax.scatter(
            inside["n_children"],
            inside["child_auc"],
            c=COL_CLOUD_INSIDE,
            alpha=float(panel_cfg.get("inside_alpha", 0.08)),
            zorder=1.8,
            **cloud_kw,
        )
    seed = int(panel_cfg.get("rng_seed", 20261214))
    outside = desc.loc[desc["guessing_position"] != "inside"].sample(frac=1.0, random_state=seed)
    if not outside.empty:
        cg: Mapping[str, Mapping[str, str]] = panel_cfg["cohort_groups"]
        strict = bool(panel_cfg.get("strict_cohort_groups", False))
        out_cols: list[str] = []
        for c_val, t_val in zip(outside["cohort"], outside["target"], strict=True):
            cs, ts = str(c_val), str(t_val)
            matched_col = next(
                (
                    resolve_color(str(s["color"]))
                    for f, s in cg.items()
                    if (
                        (cs.startswith(f) if prefixes else (f in cs))
                        and (s.get("target") is None or str(s["target"]) == ts)
                    )
                ),
                None,
            )
            if matched_col is None:
                if strict:
                    raise ValueError(f"Unclassified cohort/target in cloud panel: {(cs, ts)}.")
                matched_col = COL_MID_GREY
            out_cols.append(matched_col)
        out_kw = {**cloud_kw, "s": float(panel_cfg.get("outside_marker_size", cloud_kw["s"]))}
        ax.scatter(
            outside["n_children"],
            outside["child_auc"],
            c=out_cols,
            alpha=float(panel_cfg.get("outside_alpha", 0.35)),
            zorder=2.3,
            **out_kw,
        )

    xlim = panel_cfg.get("xlim")
    n_min = (
        float(xlim[0]) if xlim is not None else max(12.0, float(desc["n_children"].min()) * 0.90)
    )
    n_max = float(xlim[1]) if xlim is not None else float(desc["n_children"].max()) * 1.12
    x_grid = np.geomspace(n_min, n_max, int(panel_cfg.get("curve_points", 260)))
    g_lo, g_hi = (
        eval_log_interp_bounds(x_grid, curve["grid_n"], curve["grid_lo"], curve["grid_hi"])
        if curve is not None
        else guessing_bounds_auc(x_grid)
    )
    ax.plot(x_grid, g_hi, color=COL_GUESS_CURVE, lw=0.75, ls="--", clip_on=True, zorder=3.2)
    ax.plot(x_grid, g_lo, color=COL_GUESS_CURVE, lw=0.75, ls="--", clip_on=True, zorder=3.2)
    ax.axhline(0.50, color=COL_SLATE, lw=0.65, ls=":", clip_on=True, zorder=3.0)
    if chance_df is not None and peaks_cfg is not None:
        p_list = [peaks_cfg] if isinstance(peaks_cfg, Mapping) else list(peaks_cfg)
        for p_spec in p_list:
            _draw_peaks(
                ax,
                chance_df,
                p_spec,
                kind=kind,
                inc_unm=bool(panel_cfg.get("include_unmatched_peaks", False)),
            )

    xt = panel_cfg.get("xticks")
    ticks_x = (
        [int(t) if float(t).is_integer() else float(t) for t in xt]
        if xt is not None
        else [t for t in (20, 50, 100, 200, 500, 900) if n_min * 0.95 <= t <= n_max * 1.05]
    )
    ylim = panel_cfg.get("ylim", (0.15, 0.98))
    yticks = [float(y) for y in panel_cfg.get("yticks", (0.20, 0.35, 0.50, 0.65, 0.80, 0.95))]
    ax.set(
        xscale="log",
        xlim=(n_min, n_max),
        ylim=(float(ylim[0]), float(ylim[1])),
        xticks=ticks_x,
        yticks=yticks,
    )
    ax.set_xticklabels([str(t) for t in ticks_x], fontsize=font_pt("tick"), color=INK)
    ax.minorticks_off()
    lbl_pt = font_pt(str(panel_cfg.get("axis_label_role", "label")))
    if bool(panel_cfg.get("show_ylabel", True)):
        ax.set_yticklabels([f"{v:.2f}" for v in yticks], fontsize=font_pt("tick"), color=INK)
        ax.set_ylabel(
            str(panel_cfg.get("ylabel", "AUC per child")), fontsize=lbl_pt, color=INK, labelpad=2.2
        )
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=2.0, width=0.55, colors=INK)
    ax.set_xlabel(
        str(panel_cfg.get("xlabel", "Number of children (log scale)")),
        fontsize=lbl_pt,
        color=INK,
        labelpad=2.2,
    )
    pad_kw = {"pad": float(panel_cfg["title_pad"])} if "title_pad" in panel_cfg else {}
    ax.set_title(str(panel_cfg["title"]), loc="left", x=title_x, **pad_kw)
