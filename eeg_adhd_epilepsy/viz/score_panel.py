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

from eeg_adhd_epilepsy.utils.formatting import format_signed_diff
from eeg_adhd_epilepsy.viz.decoding_style import (
    COL_AUC_PURPLE,
    COL_DIVIDER,
    COL_GREY,
    COL_LIGHT_GREY,
    COL_MID_GREY,
    COL_PALE_GREY,
    COL_SLATE,
    INK,
    INK_SEC,
    MM_PER_INCH,
    SURFACE,
    add_blank_axes,
    draw_bracket_labels,
    font_pt,
    resolve_color,
)

__all__ = [
    "draw_interval_panel",
    "draw_paired_panel",
    "draw_score_panel",
    "resolve_score_panel_entries",
]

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
_DMD: dict[str, Any] = {"marker": "D", "ls": "None", "ms": 3.0, "mfc": SURFACE, "mec": INK}
_ILEG: dict[str, Any] = (
    dict(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=1, frameon=False, handlelength=1.05)
    | dict(handletextpad=0.38, labelspacing=0.22, borderpad=0.0, borderaxespad=0.0)
    | {"labelcolor": INK_SEC}
)
_LEGEND_MARKER_COLOR = INK
_LEGEND_MATCHED_MEW = 0.35
_LEGEND_UNMATCHED_MEW = 0.85
_TRANSFER_CHANCE_BAR_HEIGHT_MM = 1.333
_TRANSFER_CHANCE_LEGEND_KEY = "chance_95_single_analysis"
_Layout = tuple[list[float], tuple[float, float], list[tuple[Any, ...]], float, list[Any]]


def _col_header(ax: Axes, text: str, *, dy: float = 4.0, linespacing: float | None = 0.95) -> None:
    ak = dict(
        xy=(0.50, 1.0), xycoords="axes fraction", xytext=(0.0, dy), textcoords="offset points"
    )
    kw = {k: v for k, v in _HDR.items() if k != "linespacing"} | (
        {"linespacing": linespacing} if linespacing is not None else {}
    )
    ax.annotate(text, annotation_clip=False, fontsize=font_pt("base"), **ak, **kw)


def _style_axis(
    ax: Axes,
    ticks: Sequence[float],
    labels: Sequence[str],
    ref_x: float,
    *,
    spans: Sequence[Any] = (),
    x_pad: float = 1.6,
) -> None:
    for s0, s1 in spans:
        ax.plot([ref_x, ref_x], [s0, s1], color=COL_SLATE, ls="--", lw=0.65, zorder=1.0)
    if not spans:
        ax.axvline(ref_x, color=COL_SLATE, ls="--", lw=0.65, zorder=1.0)
    ax.set_xticks(list(ticks))
    ax.set_xticklabels(list(labels), fontsize=font_pt("tick"), color=INK)
    ax.tick_params(axis="x", pad=x_pad, colors=INK)
    ax.spines["left"].set_visible(False)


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
    rows, sc_lbls = list(panel_cfg["rows"]), panel_cfg["scope_labels"]
    scopes = [(str(s), str(sc_lbls[str(s)])) for s in panel_cfg["scopes"]]
    p_var = panel_cfg["variant"]
    ch = chance_df.assign(
        matched=chance_df["matched"].astype(bool),
        search_variant=chance_df["search_variant"].astype(str),
    )
    g_cols = ["cohort", "target", "matched", "scope", "kind", "search_variant"]
    if "tracks" in panel_cfg:
        ch = ch.loc[ch["factor"].astype(str) == str(panel_cfg["factor"])]
        ch = ch.assign(subgroup=ch["subgroup"].astype(str))
        g_cols.append("subgroup")
        tag = (0.0, True, "descriptors", "matched_eeg")
        series_defs = [(*tag, (str(tr["subgroup"]),)) for tr in panel_cfg["tracks"]]
    else:
        dy = 0.325 if panel_cfg["blocks"] else 0.24
        s_all = (
            (+dy, True, "descriptors", "matched_eeg", ()),
            (0.00, False, "descriptors", "unmatched_eeg", ()),
            (-dy, False, "metadata", "matching_variables_only", ()),
        )
        series_defs = list(s_all if panel_cfg["include_metadata"] else s_all[:2])
    grouped = {key: grp for key, grp in ch.groupby(g_cols, sort=False)}
    cells: dict[tuple[int, str], list[tuple[Any, ...]]] = {}
    for r_i, spec in enumerate(rows):
        coh, tgt = str(spec["cohort"]), str(spec["target"])
        target_sv = str(spec["variant"]) if p_var is None else str(p_var)
        skip = set(spec["skip_series"]) if "skip_series" in spec else ()
        for sc, _ in scopes:
            found: list[tuple[Any, ...]] = []
            for dy_s, is_mat, kind, s_name, extra in series_defs:
                if s_name in skip:
                    continue
                key = (coh, tgt, is_mat, sc, kind, target_sv, *extra)
                sub = grouped[key]
                if len(sub) != 1:
                    raise ValueError(f"Expected 1 chance_summary row for {key}, found {len(sub)}.")
                found.append((dy_s, s_name, is_mat, kind, sub.iloc[0]))
            cells[(r_i, sc)] = found
    return scopes, cells


def _draw_header(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], title_x: float
) -> None:
    ax = fig.add_subplot(subspec)
    ax.axis("off")
    ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=[], yticks=[])
    ax.set_title(str(panel_cfg["title"]), x=title_x, pad=float(panel_cfg["title_pad"]))
    s_lbls, l_lbls = panel_cfg["series_labels"], panel_cfg["legend_labels"]
    ms = float(panel_cfg["legend_marker_size"])
    leg_base = {
        k: float(panel_cfg[f"legend_{k}"])
        for k in ("handlelength", "handletextpad", "columnspacing")
    }
    leg_c = dict(borderpad=0.0, borderaxespad=0.0, labelcolor=INK_SEC)
    leg_top = (
        leg_base
        | leg_c
        | dict(
            loc="upper left",
            bbox_to_anchor=(title_x, float(panel_cfg["legend_bbox_y"])),
            ncol=int(panel_cfg["legend_ncol"]),
        )
    )
    ch_key = _TRANSFER_CHANCE_LEGEND_KEY if "tracks" in panel_cfg else "chance_95"
    chance_patch = mpatches.Patch(
        fc=COL_PALE_GREY, ec=COL_LIGHT_GREY, lw=0.40, label=str(l_lbls[ch_key])
    )
    if "tracks" in panel_cfg:
        mk = dict(ms=ms, mew=_LEGEND_MATCHED_MEW)
        tr_handles = [
            mlines.Line2D([], [], label=str(tr["label"]), **_style("matched_eeg", col, **mk))
            for tr in panel_cfg["tracks"]
            for col in (resolve_color(str(tr["color"])),)
        ]
        ax.add_artist(ax.legend(handles=tr_handles, **leg_top))
        ch_kw = leg_c | {k: leg_base[k] for k in ("handlelength", "handletextpad")}
        ch_kw |= dict(loc="lower left", bbox_to_anchor=(title_x, 0.0), ncol=1)
        ax.legend(handles=[chance_patch], **ch_kw)
        return
    specs = [
        (
            _style("matched_eeg", _LEGEND_MARKER_COLOR, ms=ms, mew=_LEGEND_MATCHED_MEW),
            str(s_lbls["matched_eeg"]),
        ),
        (
            _style("unmatched_eeg", _LEGEND_MARKER_COLOR, ms=ms, mew=_LEGEND_UNMATCHED_MEW),
            str(s_lbls["unmatched_eeg"]),
        ),
    ]
    if panel_cfg["legend_not_above_chance"]:
        specs.append(
            (
                _style("matched_eeg", INK_SEC, ms=ms, mew=_LEGEND_MATCHED_MEW),
                str(l_lbls["not_above_chance"]),
            )
        )
    if panel_cfg["include_metadata"]:
        specs.append(
            (
                _style("matching_variables_only", COL_GREY, ms=ms),
                str(s_lbls["matching_variables_only"]),
            )
        )
    handles: list[Any] = [mlines.Line2D([], [], **st, label=lbl) for st, lbl in specs]
    handles.append(chance_patch)
    ax.legend(handles=handles, labelspacing=0.20, **leg_top)
    for row_spec in panel_cfg["legend_group_rows"]:
        y_r = float(row_spec["y"])
        dot_kw = {"marker": "o", "ms": 3.5, "mec": "none", "ls": "None", "clip_on": False}
        txt_kw = {"fontsize": font_pt("legend"), "color": INK_SEC, "ha": "left", "va": "center"}
        for x0, gcol, glbl in row_spec["items"]:
            x_p = title_x + float(x0) * (1.0 - title_x)
            ax.plot([x_p + 0.012], [y_r], mfc=resolve_color(str(gcol)), **dot_kw)
            ax.text(x_p + 0.032, y_r, str(glbl), clip_on=False, **txt_kw)


def _draw_point(
    axes: tuple[Axes, Axes, Axes],
    y: float,
    entry: tuple[Any, ...],
    color: str,
    *,
    color_dot_by_sig: bool,
    bar_height: float,
    clamp_below_x: float | None,
    scope_short_map: Mapping[str, str] | None,
) -> None:
    ax_p, ax_a, ax_n = axes
    _, s_name, is_mat, kind, row = entry
    hi = float(row["highest_auc"])
    p95 = float(row["chance_p95"]) if kind == "descriptors" else float("nan")
    above = bool(row["above_chance"]) if kind == "descriptors" else False
    if kind == "descriptors" and np.isfinite(p95) and p95 > 0.50:
        bkw = dict(left=0.50, height=bar_height, color=COL_PALE_GREY, edgecolor=COL_LIGHT_GREY)
        ax_p.barh(y, p95 - 0.50, lw=0.35, zorder=1.6, **bkw)
    dot_col = color if (kind == "metadata" or not color_dot_by_sig or above) else INK_SEC
    z = 4.2 if kind == "metadata" else (4.6 if is_mat else 4.4)
    if clamp_below_x is not None and hi < clamp_below_x - 1e-12:
        mfc = COL_GREY if kind == "metadata" else dot_col
        ck = {"marker": "<", "ls": "None", "ms": 3.3, "mfc": mfc, "mec": SURFACE, "mew": 0.35}
        ax_p.plot(clamp_below_x, y, zorder=z, **ck)
    else:
        ax_p.plot(hi, y, **_style(s_name, dot_col), zorder=z)
    is_hi, val_pt = kind == "descriptors" and above, font_pt("value")
    akw = dict(
        fontsize=val_pt, fontweight="bold" if is_hi else "normal", color=color if is_hi else INK_SEC
    )
    if scope_short_map is not None:
        short = str(scope_short_map[str(row["best_scope"])])
        ax_a.text(0.50, y, f"{hi:.3f}", ha="right", va="center", **akw)
        ax_a.text(0.57, y, short, fontsize=font_pt("base"), color=INK_SEC, ha="left", va="center")
    else:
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
    layout: _Layout,
    n_scopes: int,
) -> Axes:
    scope, scope_lbl = scope_pair
    x_lo, x_hi, xticks, xticklabels = x_cfg
    rows, blocks = panel_cfg["rows"], panel_cfg["blocks"]
    include_meta, has_blocks = bool(panel_cfg["include_metadata"]), bool(blocks)
    dot_by_sig = bool(panel_cfg["color_dot_by_sig"])
    clamp_x = panel_cfg["clamp_below_x"]
    clamp_val = None if clamp_x is None else float(clamp_x)
    sc_short = panel_cfg["scope_short"] if bool(panel_cfg["show_scope_short"]) else None
    y_pos, y_lim, inline_hdrs, divider_shift, block_spans = layout
    block_ends = {int(b["end"]) for b in blocks}
    wr, cw = list(panel_cfg["col_width_ratios"]), float(panel_cfg["col_wspace"])
    sub_c = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=subspec, width_ratios=wr, wspace=cw)
    ax_p = fig.add_subplot(sub_c[0, 0])
    ax_a, ax_n = add_blank_axes(fig, sub_c[0, 1], y_lim), add_blank_axes(fig, sub_c[0, 2], y_lim)
    hdr_kw = {**_HDR, "fontsize": font_pt("base")}
    tracks = list(panel_cfg["tracks"]) if "tracks" in panel_cfg else []
    if not has_blocks:
        _col_header(ax_a, str(panel_cfg["auc_header"]) if tracks else "AUC")
        _col_header(ax_n, str(panel_cfg["count_header"]))
    for y_h, _blk_lbl, auc_h, cnt_h in inline_hdrs:
        if auc_h:
            ax_a.text(0.50, y_h, auc_h, clip_on=False, **hdr_kw)
        if cnt_h:
            ax_n.text(0.50, y_h, cnt_h, clip_on=False, **hdr_kw)
    ax_p.set(xlim=(x_lo, x_hi), ylim=y_lim)
    _style_axis(
        ax_p, xticks, xticklabels, 0.50, spans=block_spans, x_pad=1.5 if has_blocks else 1.6
    )
    if scope_lbl:
        ax_p.set_title(scope_lbl, fontsize=font_pt("subhead"), pad=4.0)
    if tracks:
        h_mm = float(subspec.get_position(fig).height) * float(fig.get_figheight()) * MM_PER_INCH
        mm_per_u = h_mm / max(1e-6, float(y_lim[1] - y_lim[0]))
        bar_h = _TRANSFER_CHANCE_BAR_HEIGHT_MM / mm_per_u
        step = float(panel_cfg["track_pitch_mm"]) / mm_per_u
        track_dys = [(0.5 * (len(tracks) - 1) - i) * step for i in range(len(tracks))]
    else:
        bar_h, track_dys = 0.155 if has_blocks else 0.145, None
    for r_i, spec in enumerate(rows):
        y_b = y_pos[r_i]
        if r_i < len(rows) - 1 and r_i not in block_ends:
            y_d = 0.5 * (y_b + y_pos[r_i + 1]) + divider_shift
            for ax_i in (ax_p, ax_a, ax_n):
                ax_i.axhline(y_d, color=COL_DIVIDER, lw=0.45, zorder=0.5)
        for t_i, entry in enumerate(cells[(r_i, scope)]):
            col = resolve_color(str(tracks[t_i]["color"] if tracks else spec["color"]))
            dy_e = track_dys[t_i] if track_dys is not None else float(entry[0])
            _draw_point(
                (ax_p, ax_a, ax_n),
                y_b + dy_e,
                entry,
                col,
                color_dot_by_sig=dot_by_sig,
                bar_height=bar_h,
                clamp_below_x=clamp_val,
                scope_short_map=sc_short,
            )
    if c_idx == 0:
        mark_labels = panel_cfg["row_mark_labels"]
        if mark_labels is not None and len(rows) == 1:
            yt, yl = [y_pos[0] + 0.24, y_pos[0]], [str(lbl) for lbl in mark_labels]
        else:
            shift_y = 0.12 if (not include_meta and not has_blocks and not tracks) else 0.0
            yt = [y + shift_y for y in y_pos]
            yl = [str(r["label"]) for r in rows]
        ax_p.set_yticks(yt)
        yt_kw = {"linespacing": 0.98} if (has_blocks or tracks) else {}
        ax_p.set_yticklabels(yl, fontsize=font_pt("label"), color=INK, **yt_kw)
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
            fontsize=font_pt("base"),
            color=INK,
            labelpad=float(panel_cfg["xlabel_pad"]),
        )
    return ax_p


def _top_inline_layout(n_rows: int, blocks: Sequence[Mapping[str, Any]]) -> _Layout:
    y_pos, inline_hdrs, block_spans, y_cur = [0.0] * n_rows, [], [], 0.0
    for b_idx, blk in enumerate(blocks):
        if b_idx > 0:
            y_cur -= 0.56
        y_h = y_cur - 0.14
        auc_h = str(v) if (v := blk["auc_header"]) is not None else None
        cnt_h = str(v) if (v := blk["count_header"]) is not None else None
        inline_hdrs.append((y_h, str(blk["label"]), auc_h, cnt_h))
        y_cur -= 0.68
        i0, i1 = int(blk["start"]), int(blk["end"])
        seg_top = y_cur + 0.45
        for idx in range(i0, i1 + 1):
            y_pos[idx] = y_cur
            if idx < i1:
                y_cur -= 1.00
        block_spans.append((y_cur - 0.50, seg_top))
        y_cur -= 0.50
    return y_pos, (y_cur - 0.05, inline_hdrs[0][0] + 0.60), inline_hdrs, 0.0, block_spans


def _compute_x_cfg(
    panel_cfg: Mapping[str, Any], cells: Mapping[tuple[int, str], list[tuple[Any, ...]]]
) -> tuple[float, float, list[float], list[str]]:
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
    return x_lo, x_hi, ticks, tick_labels


def _compute_layout(
    panel_cfg: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    blocks: Sequence[Mapping[str, Any]],
    cells: Mapping[tuple[int, str], list[tuple[Any, ...]]],
) -> tuple[_Layout, tuple[float, float, list[float], list[str]]]:
    if blocks:
        return _top_inline_layout(len(rows), blocks), _compute_x_cfg(panel_cfg, cells)
    top = float(len(rows) - 1)
    y_pos = [top - float(idx) for idx in range(len(rows))]
    has_tracks = "tracks" in panel_cfg
    if not bool(panel_cfg["include_metadata"]) and not has_tracks:
        y_lim, divider_shift = (-0.18, 0.42) if len(rows) == 1 else (-0.32, top + 0.56), 0.12
    else:
        y_lim, divider_shift = (-0.50, top + 0.50) if has_tracks else (-0.55, top + 0.55), 0.0
    return (y_pos, y_lim, [], divider_shift, []), _compute_x_cfg(panel_cfg, cells)


def _draw_block_labels(fig: Figure, first_ax: Axes, layout: _Layout, x_fig: float) -> None:
    tr = blended_transform_factory(fig.transFigure, first_ax.transData)
    kw = dict(
        transform=tr,
        fontweight="bold",
        color=INK,
        ha="left",
        va="bottom",
        fontsize=font_pt("subhead"),
        linespacing=0.94,
        clip_on=False,
    )
    for y_h, blk_lbl, _, _ in layout[2]:
        first_ax.text(x_fig, y_h, blk_lbl, **kw)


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
        _draw_block_labels(fig, axes[0], layout, float(panel_cfg["block_label_x"]))


def _draw_whisker(
    ax: Axes, y: float, lo: float, hi: float, med: float, lcol: str, dcol: str, alpha: float
) -> None:
    ax.plot([lo, hi], [y, y], color=lcol, lw=1.10, alpha=alpha, solid_capstyle="butt", zorder=2.8)
    ax.plot(med, y, marker="o", ls="None", ms=3.6, mfc=dcol, mec=SURFACE, mew=0.35, zorder=4.4)


def draw_interval_panel(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], data_df: pd.DataFrame
) -> Axes:
    """Draw a horizontal median-and-interval panel (difference or cross-drug transfer)."""
    has_leg, tracks = bool(panel_cfg["show_legend"]), list(panel_cfg["tracks"])
    outer = gridspec.GridSpecFromSubplotSpec(
        3 if has_leg else 2, 1, subspec, height_ratios=list(panel_cfg["height_ratios"]), hspace=0.0
    )
    ax_t = add_blank_axes(fig, outer[0, 0])
    t_kw = {"ha": "left", "va": "top", "clip_on": False, "fontsize": font_pt("title")}
    t_kw |= {"fontweight": "bold", "color": INK}
    if (tl := panel_cfg["title_linespacing"]) is not None:
        t_kw["linespacing"] = float(tl)
    ax_t.text(0.0, float(panel_cfg["title_y"]), str(panel_cfg["title"]), **t_kw)
    if (sub := panel_cfg["subtitle"]) is not None:
        skw = {
            "ha": "left",
            "va": "top",
            "clip_on": False,
            "fontsize": font_pt("base"),
            "color": INK_SEC,
        }
        ax_t.text(0.0, float(panel_cfg["subtitle_y"]), str(sub), **skw)
    if has_leg:
        ax_leg = add_blank_axes(fig, outer[1, 0])
        lk = {"marker": "o", "ls": "-", "lw": 1.10, "ms": 3.4, "mec": SURFACE, "mew": 0.35}
        h_leg = [
            mlines.Line2D([], [], color=c, mfc=c, label=str(tr["legend_label"]), **lk)
            for tr in tracks
            for c in (resolve_color(str(tr["color"])),)
        ]
        own_kw = _DMD | {"ms": 2.9, "mew": 0.90, "label": str(panel_cfg["own_legend_label"])}
        h_leg.append(mlines.Line2D([], [], **own_kw))
        ax_leg.legend(handles=h_leg, fontsize=font_pt("legend"), **_ILEG)

    body_spec, val_hdrs = outer[2 if has_leg else 1, 0], list(panel_cfg["value_headers"])
    gs_b = gridspec.GridSpecFromSubplotSpec(
        1,
        2 + len(val_hdrs),
        body_spec,
        width_ratios=list(panel_cfg["col_width_ratios"]),
        wspace=float(panel_cfg["col_wspace"]),
    )
    s_order = list(dict.fromkeys(data_df["scheme_key"].astype(str)))
    lbl_map = dict(zip(data_df["scheme_key"].astype(str), data_df["plot_label"].astype(str)))
    ml_w = float(panel_cfg["multiline_row_weight"])
    row_w = [ml_w if "\n" in lbl_map[s] else 1.0 for s in s_order]
    yc = [0.0]
    for i in range(1, len(row_w)):
        yc.append(yc[-1] - 0.5 * (row_w[i - 1] + row_w[i]))
    pb, pt = (float(v) for v in panel_cfg["ylim_pad"])
    ylim = (yc[-1] - pb * row_w[-1], yc[0] + pt * row_w[0])

    ax_lbl, ax_p = add_blank_axes(fig, gs_b[0, 0], ylim), fig.add_subplot(gs_b[0, 1])
    val_axes = [add_blank_axes(fig, gs_b[0, 2 + k], ylim) for k in range(len(val_hdrs))]
    for ax_v, hdr in zip(val_axes, val_hdrs, strict=True):
        _col_header(ax_v, str(hdr), dy=2.2, linespacing=None)

    ax_p.set(facecolor=SURFACE, xlim=tuple(float(v) for v in panel_cfg["xlim"]), ylim=ylim)
    is_tr = str(panel_cfg["interval_mode"]) == "transfer"
    bh = float(body_spec.get_position(fig).height) * float(fig.get_figheight()) * MM_PER_INCH
    pitch = float(panel_cfg["track_pitch_mm"]) if is_tr else 0.0
    dy_t = pitch / (2.0 * max(1e-6, bh / len(s_order)))
    by_sid = {} if is_tr else {str(r["scheme_key"]): r for _, r in data_df.iterrows()}
    by_ser = (
        {}
        if not is_tr
        else {(str(r["scheme_key"]), str(r["series_id"])): r for _, r in data_df.iterrows()}
    )
    v_fs, minus = font_pt("value"), "\u2212"
    l_kw = {"fontsize": font_pt("label"), "color": INK, "ha": "right", "va": "center"}
    l_kw |= {"clip_on": False, "linespacing": float(panel_cfg["label_linespacing"])}
    for i, sid in enumerate(s_order):
        yi = yc[i]
        if i < len(s_order) - 1:
            for ax_d in (ax_p, *val_axes):
                ax_d.axhline(0.5 * (yc[i] + yc[i + 1]), color=COL_DIVIDER, lw=0.45, zorder=0.5)
        ax_lbl.text(float(panel_cfg["label_x"]), yi, lbl_map[sid], **l_kw)
        if not is_tr:
            tr, r = tracks[0], by_sid[sid]
            lo_v, hi_v, med_v = (float(r[tr[k]]) for k in ("lo_col", "hi_col", "med_col"))
            lc, dc = resolve_color(str(tr["line_color"])), resolve_color(str(tr["dot_color"]))
            _draw_whisker(ax_p, yi, lo_v, hi_v, med_v, lc, dc, 1.0)
            txt = "0.000" if abs(med_v) < 5e-4 else f"{minus if med_v < 0 else '+'}{abs(med_v):.3f}"
            val_axes[0].text(0.50, yi, txt, fontsize=v_fs, color=INK, **_CTR)
            continue
        for t_idx, tr in enumerate(tracks):
            y_t, col = yi + (dy_t if t_idx == 0 else -dy_t), resolve_color(str(tr["color"]))
            r_tr = by_ser[(sid, str(tr["transfer_series"]))]
            r_own = by_ser[(sid, str(tr["own_series"]))]
            tr_m, own_m = float(r_tr["auc_median"]), float(r_own["auc_median"])
            _draw_whisker(
                ax_p, y_t, float(r_tr["auc_lo95"]), float(r_tr["auc_hi95"]), tr_m, col, col, 0.85
            )
            ax_p.plot(own_m, y_t, mew=0.85, zorder=4.7, **_DMD)
            val_axes[0].text(0.50, y_t, f"{tr_m:.3f}", fontsize=v_fs, color=col, **_CTR)
            val_axes[1].text(0.50, y_t, f"{own_m:.3f}", fontsize=v_fs, color=INK_SEC, **_CTR)

    ref_x = float(panel_cfg["ref_x"])
    xt, xtl = [float(v) for v in panel_cfg["xticks"]], [str(v) for v in panel_cfg["xticklabels"]]
    _style_axis(ax_p, xt, xtl, ref_x, x_pad=1.5)
    ax_p.set_yticks([])
    if (ch := panel_cfg["chance_label"]) is not None:
        cy = float(panel_cfg["chance_y_offset"])
        ax_p.annotate(str(ch), (ref_x, 0.0), (0.0, cy), fontsize=font_pt("base"), **_CHANCE_KW)
    xl = str(panel_cfg["xlabel"])
    ax_p.set_xlabel(
        xl, fontsize=font_pt("base"), color=INK, labelpad=1.8, x=float(panel_cfg["xlabel_x"])
    )
    return ax_p


_PAIRED_GROUP_LABELS = {"descriptor": "Feature\ntypes", "sensor": "Electrodes"}
_PAIRED_MARKER_A = dict(marker="o", ls="None", ms=4.2, mfc=COL_AUC_PURPLE, mec=SURFACE, mew=0.45)
_PAIRED_MARKER_B = dict(ls="None", mfc=SURFACE, mec=COL_AUC_PURPLE, mew=1.0)
_PAIRED_BAR_KW = dict(left=0.50, color=COL_PALE_GREY, edgecolor="none", alpha=0.85, zorder=1.2)


def draw_paired_panel(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], data_df: pd.DataFrame
) -> Axes:
    """Draw a paired before/after AUC comparison panel with signed differences."""
    outer = gridspec.GridSpecFromSubplotSpec(
        3, 1, subspec, height_ratios=[8.6, 12.0, 40.5], hspace=0.0
    )
    title = str(panel_cfg["title"])
    t_kw: dict[str, Any] = dict(
        ha="left", va="top", clip_on=False, fontsize=font_pt("title"), fontweight="bold", color=INK
    )
    if "\n" in title:
        t_kw["linespacing"] = 1.08
    add_blank_axes(fig, outer[0, 0]).text(0.0, 0.98, title, **t_kw)

    mb = panel_cfg["marker_b"]
    marker_b = _PAIRED_MARKER_B | {"marker": str(mb["marker"]), "ms": float(mb["ms"])}
    handles: list[Any] = [
        mlines.Line2D([], [], **_PAIRED_MARKER_A, label=str(panel_cfg["label_a"])),
        mlines.Line2D([], [], **marker_b, label=str(mb["label"])),
    ]
    if (chance_lbl := panel_cfg["chance_legend_label"]) is not None:
        handles.append(
            mpatches.Patch(fc=COL_PALE_GREY, ec=COL_LIGHT_GREY, lw=0.4, label=str(chance_lbl))
        )
    leg_kw = _ILEG | {
        "loc": "center left",
        "bbox_to_anchor": (0, 0.5),
        "ncol": len(handles),
        "columnspacing": 1.0,
    }
    add_blank_axes(fig, outer[1, 0]).legend(handles=handles, fontsize=font_pt("legend"), **leg_kw)

    show_labels, n_rows = bool(panel_cfg["show_labels"]), len(data_df)
    plot_col, wratios = int(show_labels), list(panel_cfg["col_width_ratios"])
    wspace = float(panel_cfg["col_wspace"])
    gs_body = gridspec.GridSpecFromSubplotSpec(
        1, plot_col + 2, outer[2, 0], width_ratios=wratios, wspace=wspace
    )
    row_ys, ylim = [float(n_rows - 1 - i) for i in range(n_rows)], (-0.55, float(n_rows - 1) + 0.55)
    modes = data_df["analysis_mode"].astype(str).tolist()
    ax_lbl = add_blank_axes(fig, gs_body[0, 0], ylim) if show_labels else None
    ax_plot = fig.add_subplot(gs_body[0, plot_col])
    ax_diff = add_blank_axes(fig, gs_body[0, plot_col + 1], ylim)
    _col_header(ax_diff, str(panel_cfg["value_header"]), dy=2.2, linespacing=0.95)
    ax_plot.set(facecolor=SURFACE, xlim=(0.495, 0.656), ylim=ylim)

    col_a, col_b, col_diff = (str(panel_cfg[k]) for k in ("val_a_col", "val_b_col", "diff_col"))
    base_fs = font_pt("base")
    lbl_kw = dict(fontsize=base_fs, color=INK, ha="right", va="center", clip_on=False)
    for idx, (_, row) in enumerate(data_df.iterrows()):
        y = row_ys[idx]
        if idx < n_rows - 1:
            same = modes[idx] == modes[idx + 1]
            color, lw = (COL_DIVIDER, 0.40) if same else (COL_LIGHT_GREY, 0.65)
            ax_plot.axhline(y - 0.50, color=color, lw=lw, zorder=0.5)
            ax_diff.axhline(y - 0.50, color=color, lw=lw, zorder=0.5)
        if ax_lbl is not None:
            ax_lbl.text(0.97, y, str(row["display_label"]), **lbl_kw)
        chance_p95 = float(row["chance_p95"])
        if np.isfinite(chance_p95) and chance_p95 > 0.50:
            ax_plot.barh(y, chance_p95 - 0.50, 0.42, **_PAIRED_BAR_KW)
        val_a, val_b, diff_val = float(row[col_a]), float(row[col_b]), float(row[col_diff])
        ax_plot.plot([val_a, val_b], [y, y], color=COL_MID_GREY, lw=1.15, zorder=2.4)
        ax_plot.plot(val_a, y, zorder=4.2, **_PAIRED_MARKER_A)
        ax_plot.plot(val_b, y, zorder=4.5, **marker_b)
        if np.isfinite(diff_val):
            ax_diff.text(
                0.29, y, format_signed_diff(diff_val), fontsize=base_fs, color=INK, va="center"
            )
    if ax_lbl is not None:
        brackets = [
            (t, min(ys), max(ys), INK)
            for k, t in _PAIRED_GROUP_LABELS.items()
            if (ys := [row_ys[i] for i, m in enumerate(modes) if m == k])
        ]
        draw_bracket_labels(ax_lbl, brackets, 0.36, 0.32, linespacing=0.86)

    ticks = (0.50, 0.55, 0.60, 0.65)
    _style_axis(ax_plot, ticks, [f"{t:.2f}" for t in ticks], 0.50, x_pad=1.6)
    ax_plot.set_yticks([])
    ax_plot.set_xlabel("Highest AUC per child", fontsize=base_fs, color=INK, labelpad=2.2, x=0.50)
    return ax_plot
