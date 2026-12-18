"""Generic multi-column score panel reading directly from ``chance_summary``."""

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
from matplotlib.transforms import blended_transform_factory

from eeg_adhd_epilepsy.viz.decoding_style import (
    COL_DIVIDER,
    COL_GREY,
    COL_LIGHT_GREY,
    COL_PALE_GREY,
    COL_SLATE,
    INK,
    INK_SEC,
    SURFACE,
    font_pt,
    resolve_color,
)

__all__ = ["draw_score_panel", "resolve_score_panel_entries"]

_SERIES_ALL = (
    (+0.24, True, "descriptors", "matched_eeg"),
    (0.00, False, "descriptors", "unmatched_eeg"),
    (-0.24, False, "metadata", "matching_variables_only"),
)
_SERIES_EEG = _SERIES_ALL[:2]
_MARKERS: dict[str, dict[str, Any]] = {
    "matched_eeg": {"marker": "o", "ls": "None", "ms": 3.9, "mew": 0.40},
    "unmatched_eeg": {"marker": "o", "ls": "None", "ms": 3.7, "mew": 0.90},
    "matching_variables_only": {"marker": "s", "ls": "None", "ms": 3.5, "mew": 0.35},
}
_CTR: dict[str, Any] = {"ha": "center", "va": "center"}
_CHANCE_KW: dict[str, Any] = dict(
    xycoords=("data", "axes fraction"),
    textcoords="offset points",
    color=INK_SEC,
    ha="center",
    va="top",
    annotation_clip=False,
)
_HDR: dict[str, Any] = dict(
    fontweight="bold", color=INK_SEC, ha="center", va="bottom", linespacing=0.95
)


def _style(
    series: str, color: str, *, ms: float | None = None, mew: float | None = None
) -> dict[str, Any]:
    st = {
        **_MARKERS[series],
        **({"ms": ms} if ms is not None else {}),
        **({"mew": mew} if mew is not None else {}),
    }
    is_meta = series == "matching_variables_only"
    face = color if series == "matched_eeg" else (COL_GREY if is_meta else SURFACE)
    return {**st, "mfc": face, "mec": SURFACE if (series == "matched_eeg" or is_meta) else color}


def resolve_score_panel_entries(
    panel_cfg: Mapping[str, Any], chance_df: pd.DataFrame
) -> tuple[list[tuple[str, str]], dict[tuple[int, str], list[tuple[Any, ...]]]]:
    """Resolve panel cells from ``chance_df`` keyed by cohort, target, scope, and search_variant."""
    rows, scopes = list(panel_cfg["rows"]), [tuple(s) for s in panel_cfg["scopes"]]
    series_defs = _SERIES_ALL if panel_cfg["include_metadata"] else _SERIES_EEG
    g_cols = ["cohort", "target", "matched", "scope", "kind", "search_variant"]
    ch = chance_df.assign(
        matched=chance_df["matched"].astype(bool),
        search_variant=chance_df["search_variant"].astype(str),
    )
    grouped = {key: grp for key, grp in ch.groupby(g_cols, sort=False)}
    cells: dict[tuple[int, str], list[tuple[Any, ...]]] = {}
    p_var = panel_cfg["variant"]
    for r_i, spec in enumerate(rows):
        coh, tgt = spec["cohort"], str(spec["target"])
        target_sv = str(spec["variant"]) if p_var is None else str(p_var)
        for sc, _ in scopes:
            found: list[tuple[Any, ...]] = []
            if coh is not None:
                for dy, is_mat, kind, s_name in series_defs:
                    key = (str(coh), tgt, is_mat, sc, kind, target_sv)
                    sub = grouped[key]
                    if len(sub) != 1:
                        raise ValueError(
                            f"Expected 1 chance_summary row for {key}, found {len(sub)}."
                        )
                    found.append((dy, s_name, is_mat, kind, sub.iloc[0]))
            cells[(r_i, sc)] = found
    return scopes, cells


def _draw_header(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], title_x: float
) -> None:
    ax = fig.add_subplot(subspec)
    ax.axis("off")
    ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=[], yticks=[])
    ax.set_title(str(panel_cfg["title"]), x=title_x, pad=float(panel_cfg["title_pad"]))
    if not panel_cfg["show_legend"]:
        return
    s_lbls, l_lbls = panel_cfg["series_labels"], panel_cfg["legend_labels"]
    col = resolve_color(str(panel_cfg["legend_marker_color"]))
    ms = float(panel_cfg["legend_marker_size"])
    mew_m, mew_u = float(panel_cfg["legend_matched_mew"]), float(panel_cfg["legend_unmatched_mew"])
    specs = [
        (_style("matched_eeg", col, ms=ms, mew=mew_m), str(s_lbls["matched_eeg"])),
        (_style("unmatched_eeg", col, ms=ms, mew=mew_u), str(s_lbls["unmatched_eeg"])),
    ]
    if panel_cfg["legend_not_above_chance"]:
        specs.append(
            (_style("matched_eeg", INK_SEC, ms=ms, mew=mew_m), str(l_lbls["not_above_chance"]))
        )
    if panel_cfg["include_metadata"]:
        specs.append(
            (
                _style("matching_variables_only", COL_GREY, ms=ms),
                str(s_lbls["matching_variables_only"]),
            )
        )
    handles: list[Any] = [mlines.Line2D([], [], **st, label=lbl) for st, lbl in specs]
    handles.append(
        mpatches.Patch(fc=COL_PALE_GREY, ec=COL_LIGHT_GREY, lw=0.40, label=str(l_lbls["chance_95"]))
    )
    leg_kw = {
        k: float(panel_cfg[f"legend_{k}"])
        for k in ("handlelength", "handletextpad", "columnspacing")
    }
    leg_kw |= dict(
        loc="upper left",
        bbox_to_anchor=(title_x, float(panel_cfg["legend_bbox_y"])),
        ncol=len(handles),
    )
    ax.legend(handles=handles, borderpad=0.0, borderaxespad=0.0, labelcolor=INK_SEC, **leg_kw)


def _draw_point(
    axes: tuple[Axes, Axes, Axes],
    y: float,
    entry: tuple[Any, ...],
    color: str,
    *,
    color_dot_by_sig: bool,
) -> None:
    ax_p, ax_a, ax_n = axes
    _, s_name, is_mat, kind, row = entry
    hi = float(row["highest_auc"])
    p95 = float(row["chance_p95"]) if kind == "descriptors" else float("nan")
    above = bool(row["above_chance"]) if kind == "descriptors" else False
    if kind == "descriptors" and np.isfinite(p95) and p95 > 0.50:
        bkw = dict(left=0.50, height=0.145, color=COL_PALE_GREY, edgecolor=COL_LIGHT_GREY)
        ax_p.barh(y, p95 - 0.50, lw=0.35, zorder=1.6, **bkw)
    dot_col = color if (kind == "metadata" or not color_dot_by_sig or above) else INK_SEC
    z = 4.2 if kind == "metadata" else (4.6 if is_mat else 4.4)
    ax_p.plot(hi, y, **_style(s_name, dot_col), zorder=z)
    is_hi, val_pt = kind == "descriptors" and above, font_pt("value")
    akw = dict(
        fontsize=val_pt, fontweight="bold" if is_hi else "normal", color=color if is_hi else INK_SEC
    )
    ax_a.text(0.50, y, f"{hi:.3f}", **akw, **_CTR)
    cnt = str(row["counts_label"]).strip().replace(" / ", "/")
    ax_n.text(0.50, y, cnt, fontsize=val_pt, color=INK_SEC if kind == "metadata" else INK, **_CTR)


def _draw_scope(
    fig: Figure,
    subspec: SubplotSpec,
    c_idx: int,
    scope_pair: tuple[str, str],
    panel_cfg: Mapping[str, Any],
    cells: Mapping[tuple[int, str], list[tuple[Any, ...]]],
    x_cfg: tuple[float, float, list[float], list[str]],
    layout: tuple[list[float], tuple[float, float], list[tuple[float, str]], float],
    n_scopes: int,
) -> Axes:
    scope, scope_lbl = scope_pair
    x_lo, x_hi, xticks, xticklabels = x_cfg
    rows, blocks = panel_cfg["rows"], panel_cfg["blocks"]
    include_meta = bool(panel_cfg["include_metadata"])
    dot_by_sig = bool(panel_cfg["color_dot_by_sig"])
    y_pos, y_lim, inline_hdrs, divider_shift = layout
    block_ends = {int(b["end"]) for b in blocks}
    wr, cw = list(panel_cfg["col_width_ratios"]), float(panel_cfg["col_wspace"])
    sub_c = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=subspec, width_ratios=wr, wspace=cw)
    ax_p, ax_a, ax_n = (fig.add_subplot(sub_c[0, i]) for i in range(3))
    hdr_kw = {**_HDR, "fontsize": font_pt("base")}
    ann_kw = dict(xy=(0.50, 1.0), xycoords="axes fraction", xytext=(0.0, 4.0))
    ann_kw |= dict(textcoords="offset points", annotation_clip=False)
    for ax_t, hdr in ((ax_a, "AUC"), (ax_n, str(panel_cfg["count_header"]))):
        ax_t.set(xlim=(0.0, 1.0), ylim=y_lim, xticks=[], yticks=[])
        ax_t.axis("off")
        ax_t.annotate(hdr, **ann_kw, **hdr_kw)
    for y_h, txt in inline_hdrs:
        ax_n.text(0.50, y_h, txt, clip_on=False, **hdr_kw)
    ax_p.set(xlim=(x_lo, x_hi), ylim=y_lim, xticks=xticks)
    ax_p.axvline(0.50, color=COL_SLATE, ls="--", lw=0.65, zorder=1.0)
    ax_p.set_title(scope_lbl, fontsize=font_pt("subhead"), pad=4.0)
    for r_i, spec in enumerate(rows):
        y_b = y_pos[r_i]
        if r_i < len(rows) - 1:
            is_blk = r_i in block_ends
            y_d = (y_b - 0.50 if is_blk else 0.5 * (y_b + y_pos[r_i + 1])) + divider_shift
            dc, dlw = (COL_LIGHT_GREY, 0.75) if is_blk else (COL_DIVIDER, 0.45)
            for ax_i in (ax_p, ax_a, ax_n):
                ax_i.axhline(y_d, color=dc, lw=dlw, zorder=0.5)
        entries = cells[(r_i, scope)]
        if not entries:
            ax_p.text(0.5 * (x_lo + x_hi), y_b, "not run", color=INK_SEC, style="italic", **_CTR)
            for ax_i in (ax_a, ax_n):
                ax_i.text(0.50, y_b, "\u2014", color=INK_SEC, **_CTR)
            continue
        col = resolve_color(str(spec["color"]))
        for entry in entries:
            _draw_point(
                (ax_p, ax_a, ax_n), y_b + float(entry[0]), entry, col, color_dot_by_sig=dot_by_sig
            )
    ax_p.set_xticklabels(xticklabels, color=INK)
    ax_p.tick_params(axis="x", pad=1.6, colors=INK)
    ax_p.spines["left"].set_visible(False)
    if c_idx == 0:
        mark_labels = panel_cfg["row_mark_labels"]
        if mark_labels is not None and len(rows) == 1:
            yt, yl = [y_pos[0] + 0.24, y_pos[0]], [str(lbl) for lbl in mark_labels]
        else:
            yt = [y + (0.12 if not include_meta and not blocks else 0.0) for y in y_pos]
            yl = [str(r["label"]) for r in rows]
        ax_p.set_yticks(yt)
        ax_p.set_yticklabels(yl, fontsize=font_pt("label"), color=INK)
        ax_p.tick_params(axis="y", length=0.0, pad=3.5)
        if panel_cfg["chance_label"]:
            ax_p.annotate(
                str(panel_cfg["chance_label"]),
                xy=(0.50, 0.0),
                xytext=(0.0, float(panel_cfg["chance_y_offset"])),
                **_CHANCE_KW,
            )
    else:
        ax_p.set_yticks([])
    if c_idx == n_scopes // 2:
        ax_p.set_xlabel(
            str(panel_cfg["xlabel"]),
            fontsize=font_pt(str(panel_cfg["xlabel_role"])),
            color=INK,
            labelpad=float(panel_cfg["xlabel_pad"]),
        )
    return ax_p


def _compute_layout(
    panel_cfg: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    blocks: Sequence[Mapping[str, Any]],
    cells: Mapping[tuple[int, str], list[tuple[Any, ...]]],
) -> tuple[
    tuple[list[float], tuple[float, float], list[tuple[float, str]], float],
    tuple[float, float, list[float], list[str]],
]:
    include_meta = bool(panel_cfg["include_metadata"])
    hdrs = {
        int(b["start"]): str(b["count_header"])
        for b in blocks
        if int(b["start"]) > 0 and "count_header" in b
    }
    offsets, acc = [], 0.0
    for idx in range(len(rows)):
        acc += 0.78 if idx in hdrs else 0.0
        offsets.append(acc)
    top = float(len(rows) - 1) + acc
    y_pos = [top - float(idx) - offsets[idx] for idx in range(len(rows))]
    if not include_meta and not blocks:
        y_lim, divider_shift = (-0.18, 0.42) if len(rows) == 1 else (-0.32, top + 0.56), 0.12
    else:
        y_lim, divider_shift = (-0.55, top + 0.55), 0.0
    layout = (y_pos, y_lim, [(y_pos[s] + 0.56, h) for s, h in sorted(hdrs.items())], divider_shift)
    vals: list[float] = []
    for entries in cells.values():
        for _, _, _, kind, row in entries:
            vals.append(float(row["highest_auc"]))
            if kind == "descriptors" and np.isfinite(p95 := float(row["chance_p95"])):
                vals.append(p95)
    vmin, vmax = min(vals), max(vals)
    xlim_cfg, xt_cfg, xtl_cfg = panel_cfg["xlim"], panel_cfg["xticks"], panel_cfg["xticklabels"]
    x_lo, x_hi = (
        (float(xlim_cfg[0]), float(xlim_cfg[1]))
        if xlim_cfg is not None
        else (round(min(vmin, 0.485) - 0.016, 3), round(max(vmax, 0.705) + 0.016, 3))
    )
    ticks = (
        [float(t) for t in xt_cfg]
        if xt_cfg is not None
        else (
            ([0.4] if vmin <= 0.405 else [])
            + [0.5, 0.6, 0.7]
            + [t for t, thr in ((0.8, 0.785), (0.9, 0.885)) if vmax >= thr]
        )
    )
    tick_labels = (
        [str(lbl) for lbl in xtl_cfg] if xtl_cfg is not None else [f"{v:.1f}" for v in ticks]
    )
    return layout, (x_lo, x_hi, ticks, tick_labels)


def draw_score_panel(
    fig: Figure,
    subspec: SubplotSpec,
    panel_cfg: Mapping[str, Any],
    chance_df: pd.DataFrame,
    *,
    title_x: float = 0.0,
) -> None:
    """Draw a multi-column score panel directly from ``chance_df``."""
    rows, blocks = list(panel_cfg["rows"]), list(panel_cfg["blocks"])
    scopes, cells = resolve_score_panel_entries(panel_cfg, chance_df)
    layout, x_cfg = _compute_layout(panel_cfg, rows, blocks, cells)
    hdr_r = float(panel_cfg["header_ratio"])
    outer = gridspec.GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=subspec,
        height_ratios=[hdr_r, 1.0 - hdr_r],
        hspace=float(panel_cfg["header_hspace"]),
    )
    _draw_header(fig, outer[0, 0], panel_cfg, title_x)
    gs_cols = gridspec.GridSpecFromSubplotSpec(
        1, len(scopes), subplot_spec=outer[1, 0], wspace=float(panel_cfg["scope_wspace"])
    )
    axes = [
        _draw_scope(fig, gs_cols[0, i], i, sc, panel_cfg, cells, x_cfg, layout, len(scopes))
        for i, sc in enumerate(scopes)
    ]
    if blocks and axes:
        first_ax, x_fig = axes[0], float(panel_cfg["block_label_x"])
        tr = blended_transform_factory(fig.transFigure, first_ax.transData)
        kw = dict(transform=tr, fontweight="bold", color=INK, ha="left", va="center")
        for blk in blocks:
            y_mid = 0.5 * (layout[0][int(blk["start"])] + layout[0][int(blk["end"])])
            first_ax.text(x_fig, y_mid, str(blk["label"]), linespacing=1.08, clip_on=False, **kw)
