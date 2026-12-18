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

_SCOPES = (
    ("EC_baseline", "Eyes closed"),
    ("EO_baseline", "Eyes open"),
    ("pooled", "Both eye states"),
)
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
_CHANCE_KW: dict[str, Any] = {
    "xycoords": ("data", "axes fraction"),
    "textcoords": "offset points",
    "color": INK_SEC,
    "ha": "center",
    "va": "top",
    "annotation_clip": False,
}
_HDR: dict[str, Any] = {
    "fontweight": "bold",
    "color": INK_SEC,
    "ha": "center",
    "va": "bottom",
    "linespacing": 0.95,
    "clip_on": False,
}


def _style(
    series: str,
    color: str,
    *,
    ms: float | None = None,
    mew: float | None = None,
) -> dict[str, Any]:
    st = {
        **_MARKERS[series],
        **({"ms": ms} if ms is not None else {}),
        **({"mew": mew} if mew is not None else {}),
    }
    is_meta = series == "matching_variables_only"
    face = color if series == "matched_eeg" else (COL_GREY if is_meta else SURFACE)
    edge = SURFACE if (series == "matched_eeg" or is_meta) else color
    return {**st, "mfc": face, "mec": edge}


def _draw_not_run(axes: tuple[Axes, Axes, Axes], y: float, x_mid: float) -> None:
    axes[0].text(x_mid, y, "not run", color=INK_SEC, style="italic", **_CTR)
    axes[1].text(0.50, y, "\u2014", color=INK_SEC, **_CTR)
    axes[2].text(0.50, y, "\u2014", color=INK_SEC, **_CTR)


def resolve_score_panel_entries(
    panel_cfg: Mapping[str, Any], chance_df: pd.DataFrame
) -> tuple[list[tuple[str, str]], dict[tuple[int, str], list[tuple[Any, ...]]]]:
    """Resolve panel cells from ``chance_df`` keyed by cohort, target, scope, and search_variant."""
    rows = list(panel_cfg["rows"])
    scopes = [tuple(s) for s in panel_cfg.get("scopes", _SCOPES)]
    dy_step = float(panel_cfg.get("dy_step", 0.24))
    s_all = (
        (+dy_step, True, "descriptors", "matched_eeg"),
        (0.00, False, "descriptors", "unmatched_eeg"),
        (-dy_step, False, "metadata", "matching_variables_only"),
    )
    series_defs = s_all if bool(panel_cfg.get("include_metadata", True)) else s_all[:2]
    g_cols = ["cohort", "target", "matched", "scope", "kind", "search_variant"]
    ch = chance_df.assign(
        matched=chance_df["matched"].astype(bool),
        search_variant=chance_df["search_variant"].astype(str),
    )
    grouped = {key: grp for key, grp in ch.groupby(g_cols, sort=False)}

    cells: dict[tuple[int, str], list[tuple[Any, ...]]] = {}
    for r_i, spec in enumerate(rows):
        coh, tgt = spec.get("cohort"), str(spec["target"])
        skip = set(spec.get("scopes_not_run") or ())
        target_sv = "all" if spec.get("variant") is None else str(spec["variant"])
        for sc, _ in scopes:
            found: list[tuple[Any, ...]] = []
            if coh is not None and sc not in skip:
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
    fig: Figure,
    subspec: SubplotSpec,
    panel_cfg: Mapping[str, Any],
    title_x: float,
) -> None:
    ax = fig.add_subplot(subspec)
    ax.axis("off")
    ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=[], yticks=[])
    if panel_cfg.get("title"):
        if bool(panel_cfg.get("title_in_axes", False)):
            ax.text(
                title_x,
                0.98,
                str(panel_cfg["title"]),
                fontsize=font_pt("title"),
                fontweight="bold",
                color=INK,
                ha="left",
                va="top",
                linespacing=1.10,
                clip_on=False,
            )
        else:
            pad_kw = {"pad": float(panel_cfg["title_pad"])} if "title_pad" in panel_cfg else {}
            ax.set_title(str(panel_cfg["title"]), x=title_x, **pad_kw)
    if not bool(panel_cfg.get("show_legend", True)):
        return

    s_lbls, l_lbls = panel_cfg["series_labels"], panel_cfg["legend_labels"]
    col = resolve_color(str(panel_cfg.get("legend_marker_color", INK)))
    ms = float(panel_cfg.get("legend_marker_size", 3.8))
    mew_m = float(panel_cfg.get("legend_matched_mew", 0.40))
    mew_u = float(panel_cfg.get("legend_unmatched_mew", 0.90))
    specs: list[tuple[dict[str, Any], str]] = [
        (_style("matched_eeg", col, ms=ms, mew=mew_m), str(s_lbls["matched_eeg"])),
        (_style("unmatched_eeg", col, ms=ms, mew=mew_u), str(s_lbls["unmatched_eeg"])),
    ]
    if bool(panel_cfg.get("legend_not_above_chance", False)):
        specs.append(
            (_style("matched_eeg", INK_SEC, ms=ms, mew=mew_m), str(l_lbls["not_above_chance"]))
        )
    if bool(panel_cfg.get("include_metadata", True)):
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
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(title_x, float(panel_cfg.get("legend_bbox_y", 0.34))),
        ncol=int(panel_cfg.get("legend_ncol", len(handles))),
        handlelength=float(panel_cfg.get("legend_handlelength", 1.0)),
        handletextpad=float(panel_cfg.get("legend_handletextpad", 0.32)),
        columnspacing=float(panel_cfg.get("legend_columnspacing", 1.0)),
        labelspacing=float(panel_cfg.get("legend_labelspacing", 0.20)),
        borderpad=0.0,
        borderaxespad=0.0,
        labelcolor=INK_SEC,
    )
    group_rows = panel_cfg.get("legend_group_rows") or ()
    if group_rows:
        y_slots = list(
            panel_cfg.get("legend_group_ys") or ([0.20] if len(group_rows) == 1 else [0.22, 0.04])
        )
        for y_r, items in zip(y_slots, group_rows, strict=True):
            for x0, gcol, glbl in items:
                x_pos = title_x + float(x0) * (1.0 - title_x)
                ax.plot(
                    [x_pos + 0.012],
                    [float(y_r)],
                    marker="o",
                    ms=3.5,
                    mfc=resolve_color(str(gcol)),
                    mec="none",
                    ls="None",
                    clip_on=False,
                )
                ax.text(
                    x_pos + 0.032,
                    float(y_r),
                    str(glbl),
                    fontsize=font_pt("legend"),
                    color=INK_SEC,
                    ha="left",
                    va="center",
                    clip_on=False,
                )


def _draw_point(
    axes: tuple[Axes, Axes, Axes],
    y: float,
    entry: tuple[Any, ...],
    color: str,
    *,
    color_dot_by_sig: bool,
    clamp_below_x: float | None = None,
    scope_short_map: Mapping[str, str] | None = None,
    marker_scale: float = 1.0,
) -> None:
    ax_p, ax_a, ax_n = axes
    _, s_name, is_mat, kind, row = entry
    hi = float(row["highest_auc"])
    p95 = float(row["chance_p95"]) if kind == "descriptors" else float("nan")
    above = bool(row["above_chance"]) if kind == "descriptors" else False
    if kind == "descriptors" and np.isfinite(p95) and p95 > 0.50:
        ax_p.barh(
            y,
            p95 - 0.50,
            left=0.50,
            height=0.155,
            color=COL_PALE_GREY,
            edgecolor=COL_LIGHT_GREY,
            lw=0.35,
            zorder=1.6,
        )
    dot_col = color if (kind == "metadata" or not color_dot_by_sig or above) else INK_SEC
    z = 4.2 if kind == "metadata" else (4.6 if is_mat else 4.4)
    if clamp_below_x is not None and hi < clamp_below_x - 1e-12:
        ax_p.plot(
            clamp_below_x,
            y,
            marker="<",
            ls="None",
            ms=3.3 * marker_scale,
            mfc=COL_GREY if kind == "metadata" else dot_col,
            mec=SURFACE,
            mew=0.35,
            zorder=z,
        )
    else:
        st = _style(s_name, dot_col, ms=_MARKERS[s_name]["ms"] * marker_scale)
        ax_p.plot(hi, y, **st, zorder=z)
    is_hi = kind == "descriptors" and above
    val_pt = font_pt("value")
    auc_col = color if is_hi else INK_SEC
    auc_fw = "bold" if is_hi else "normal"
    if scope_short_map is not None:
        raw_sc = str(row["best_scope"])
        if raw_sc not in scope_short_map:
            raise ValueError(f"Unknown best_scope {raw_sc!r} for score panel.")
        ax_a.text(
            0.50,
            y,
            f"{hi:.3f}",
            fontsize=val_pt,
            fontweight=auc_fw,
            color=auc_col,
            ha="right",
            va="center",
        )
        ax_a.text(
            0.57,
            y,
            str(scope_short_map[raw_sc]),
            fontsize=font_pt("base"),
            color=INK_SEC,
            ha="left",
            va="center",
        )
    else:
        ax_a.text(0.50, y, f"{hi:.3f}", fontsize=val_pt, fontweight=auc_fw, color=auc_col, **_CTR)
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
    layout: tuple[
        list[float],
        tuple[float, float],
        list[tuple[float, str, str | None, str | None]],
        float,
        list[tuple[float, float]],
    ],
    n_scopes: int,
) -> Axes:
    scope, scope_lbl = scope_pair
    x_lo, x_hi, xticks, xticklabels = x_cfg
    rows, blocks = panel_cfg["rows"], panel_cfg.get("blocks", ())
    include_meta = bool(panel_cfg.get("include_metadata", True))
    top_inline = str(panel_cfg.get("block_style", "left_margin")) == "top_inline"
    y_pos, y_lim, inline_hdrs, divider_shift, block_spans = layout
    dot_by_sig = bool(panel_cfg.get("color_dot_by_sig", False))
    clamp_x = panel_cfg.get("clamp_below_x")
    clamp_val = None if clamp_x is None else float(clamp_x)
    sc_short = (
        panel_cfg.get("scope_short") if bool(panel_cfg.get("show_scope_short", False)) else None
    )
    m_scale = float(panel_cfg.get("marker_scale", 1.0))
    top_hdr = next(
        (str(b["count_header"]) for b in blocks if int(b["start"]) == 0 and b.get("count_header")),
        str(panel_cfg.get("count_header", "n\npos/neg")),
    )
    sub_c = gridspec.GridSpecFromSubplotSpec(
        1,
        3,
        subplot_spec=subspec,
        width_ratios=list(panel_cfg.get("col_width_ratios", (1.0, 0.24, 0.34))),
        wspace=float(panel_cfg.get("col_wspace", 0.05)),
    )
    ax_p, ax_a, ax_n = (fig.add_subplot(sub_c[0, i]) for i in range(3))
    hdr_kw = {**_HDR, "fontsize": font_pt("base")}
    for ax_t, hdr in ((ax_a, str(panel_cfg.get("auc_header", "AUC"))), (ax_n, top_hdr)):
        ax_t.set(xlim=(0.0, 1.0), ylim=y_lim, xticks=[], yticks=[])
        ax_t.axis("off")
        if not top_inline:
            ax_t.annotate(
                hdr,
                xy=(0.50, 1.0),
                xycoords="axes fraction",
                xytext=(0.0, 4.0),
                textcoords="offset points",
                annotation_clip=False,
                **{k: v for k, v in hdr_kw.items() if k != "clip_on"},
            )
    for y_h, _blk_lbl, auc_h, cnt_h in inline_hdrs:
        if auc_h:
            ax_a.text(0.50, y_h, auc_h, **hdr_kw)
        if cnt_h:
            ax_n.text(0.50, y_h, cnt_h, **hdr_kw)
    ax_p.set(xlim=(x_lo, x_hi), ylim=y_lim, xticks=xticks)
    if block_spans:
        for seg_bot, seg_top in block_spans:
            ax_p.plot(
                [0.50, 0.50], [seg_bot, seg_top], color=COL_SLATE, ls="--", lw=0.65, zorder=1.0
            )
    else:
        ax_p.axvline(0.50, color=COL_SLATE, ls="--", lw=0.65, zorder=1.0)
    if scope_lbl and not bool(panel_cfg.get("hide_scope_title", False)):
        ax_p.set_title(
            scope_lbl, fontsize=font_pt("subhead"), pad=float(panel_cfg.get("scope_title_pad", 4.0))
        )
    for r_i, spec in enumerate(rows):
        y_b = y_pos[r_i]
        if r_i < len(rows) - 1:
            is_blk = bool(spec.get("block_after"))
            if not (top_inline and is_blk):
                y_d = (y_b - 0.50 if is_blk else 0.5 * (y_b + y_pos[r_i + 1])) + divider_shift
                dc, dlw = (COL_LIGHT_GREY, 0.75) if is_blk else (COL_DIVIDER, 0.45)
                for ax_i in (ax_p, ax_a, ax_n):
                    ax_i.axhline(y_d, color=dc, lw=dlw, zorder=0.5)
        entries = cells[(r_i, scope)]
        if not entries:
            _draw_not_run((ax_p, ax_a, ax_n), y_b, 0.5 * (x_lo + x_hi))
            continue
        col = resolve_color(str(spec["color"]))
        for entry in entries:
            _draw_point(
                (ax_p, ax_a, ax_n),
                y_b + float(entry[0]),
                entry,
                col,
                color_dot_by_sig=dot_by_sig,
                clamp_below_x=clamp_val,
                scope_short_map=sc_short,
                marker_scale=m_scale,
            )
    ax_p.set_xticklabels(xticklabels, color=INK)
    ax_p.tick_params(axis="x", pad=1.5, colors=INK)
    ax_p.spines["left"].set_visible(False)
    if c_idx == 0:
        mark_labels = panel_cfg.get("row_mark_labels")
        if mark_labels is not None and len(rows) == 1:
            yt, yl = [y_pos[0] + 0.24, y_pos[0]], [str(lbl) for lbl in mark_labels]
        else:
            yt = [y + (0.12 if not include_meta and not blocks else 0.0) for y in y_pos]
            yl = [str(r["label"]) for r in rows]
        ax_p.set_yticks(yt)
        ax_p.set_yticklabels(yl, fontsize=font_pt("label"), color=INK, linespacing=0.98)
        ax_p.tick_params(axis="y", length=0.0, pad=3.5)
        if not bool(panel_cfg.get("drop_chance_label", False)):
            ax_p.annotate(
                str(panel_cfg.get("chance_label", "chance")),
                xy=(0.50, 0.0),
                xytext=(0.0, float(panel_cfg.get("chance_y_offset", -12.0))),
                **_CHANCE_KW,
            )
    else:
        ax_p.set_yticks([])
    if c_idx == n_scopes // 2:
        ax_p.set_xlabel(
            str(panel_cfg.get("xlabel", "Highest AUC across analyses")),
            fontsize=font_pt(str(panel_cfg.get("xlabel_role", "label"))),
            color=INK,
            labelpad=float(panel_cfg.get("xlabel_pad", 4.0)),
            x=float(panel_cfg.get("xlabel_x", 0.5)),
        )
    return ax_p


def _compute_layout(
    panel_cfg: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    blocks: Sequence[Mapping[str, Any]],
    cells: Mapping[tuple[int, str], list[tuple[Any, ...]]],
) -> tuple[
    tuple[
        list[float],
        tuple[float, float],
        list[tuple[float, str, str | None, str | None]],
        float,
        list[tuple[float, float]],
    ],
    tuple[float, float, list[float], list[str]],
]:
    include_meta = bool(panel_cfg.get("include_metadata", True))
    top_inline = str(panel_cfg.get("block_style", "left_margin")) == "top_inline"
    if top_inline and blocks:
        y_pos = [0.0] * len(rows)
        inline_hdrs: list[tuple[float, str, str | None, str | None]] = []
        block_spans: list[tuple[float, float]] = []
        y_cur = 0.0
        blk_gap = float(panel_cfg.get("block_gap", 0.72))
        hdr_drop = float(panel_cfg.get("block_header_drop", 0.72))
        for b_idx, blk in enumerate(blocks):
            if b_idx > 0:
                y_cur -= blk_gap
            y_base_hdr = y_cur - 0.14
            auc_h = str(blk["auc_header"]) if blk.get("auc_header") else None
            cnt_h = str(blk["count_header"]) if blk.get("count_header") else None
            inline_hdrs.append((y_base_hdr, str(blk["label"]), auc_h, cnt_h))
            y_cur -= hdr_drop
            i0, i1 = int(blk["start"]), int(blk["end"])
            seg_top = y_cur + 0.45
            for idx in range(i0, i1 + 1):
                y_pos[idx] = y_cur
                if idx < i1:
                    y_cur -= 1.00
            block_spans.append((y_cur - 0.50, seg_top))
            y_cur -= 0.50
        y_top = inline_hdrs[0][0] + float(panel_cfg.get("top_pad", 0.54))
        y_lim = (y_cur - 0.05, y_top)
        layout = (y_pos, y_lim, inline_hdrs, 0.0, block_spans)
    else:
        hdrs = {
            int(b["start"]): str(b["count_header"])
            for b in blocks
            if int(b["start"]) > 0 and b.get("count_header")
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
        layout = (
            y_pos,
            y_lim,
            [(y_pos[s] + 0.56, "", None, h) for s, h in sorted(hdrs.items())],
            divider_shift,
            [],
        )

    vals: list[float] = []
    for entries in cells.values():
        for _, _, _, kind, row in entries:
            vals.append(float(row["highest_auc"]))
            if kind == "descriptors" and np.isfinite(p95 := float(row["chance_p95"])):
                vals.append(p95)
    vmin, vmax = min(vals), max(vals)

    xlim_cfg = panel_cfg.get("xlim")
    if xlim_cfg is not None:
        x_lo, x_hi = float(xlim_cfg[0]), float(xlim_cfg[1])
    else:
        x_lo, x_hi = round(min(vmin, 0.485) - 0.016, 3), round(max(vmax, 0.705) + 0.016, 3)
    ticks = (
        [float(t) for t in panel_cfg["xticks"]]
        if panel_cfg.get("xticks") is not None
        else (
            ([0.4] if vmin <= 0.405 else [])
            + [0.5, 0.6, 0.7]
            + [t for t, thr in ((0.8, 0.785), (0.9, 0.885)) if vmax >= thr]
        )
    )
    tick_labels = (
        [str(lbl) for lbl in panel_cfg["xticklabels"]]
        if panel_cfg.get("xticklabels") is not None
        else [f"{v:.1f}" for v in ticks]
    )
    return layout, (x_lo, x_hi, ticks, tick_labels)


def _draw_block_labels(
    fig: Figure,
    first_ax: Axes,
    blocks: Sequence[Mapping[str, Any]],
    layout: tuple[
        list[float],
        tuple[float, float],
        list[tuple[float, str, str | None, str | None]],
        float,
        list[tuple[float, float]],
    ],
    x_fig: float,
    *,
    top_inline: bool,
) -> None:
    trans = blended_transform_factory(fig.transFigure, first_ax.transData)
    if top_inline:
        kw = {
            "transform": trans,
            "fontsize": font_pt("subhead"),
            "fontweight": "bold",
            "color": INK,
            "ha": "left",
            "va": "bottom",
            "linespacing": 0.94,
            "clip_on": False,
        }
        for y_h, blk_lbl, _, _ in layout[2]:
            first_ax.text(x_fig, y_h, blk_lbl, **kw)
        return
    kw = {
        "transform": trans,
        "fontweight": "bold",
        "color": INK,
        "ha": "left",
        "va": "center",
        "linespacing": 1.08,
        "clip_on": False,
    }
    for blk in blocks:
        y_mid = 0.5 * (layout[0][int(blk["start"])] + layout[0][int(blk["end"])])
        first_ax.text(x_fig, y_mid, str(blk["label"]), **kw)


def draw_score_panel(
    fig: Figure,
    subspec: SubplotSpec,
    panel_cfg: Mapping[str, Any],
    chance_df: pd.DataFrame,
    *,
    title_x: float = 0.0,
) -> None:
    """Draw a multi-column score panel directly from ``chance_df``."""
    rows, blocks = list(panel_cfg["rows"]), list(panel_cfg.get("blocks", ()))
    scopes, cells = resolve_score_panel_entries(panel_cfg, chance_df)
    layout, x_cfg = _compute_layout(panel_cfg, rows, blocks, cells)
    def_hdr = 0.088 if len(rows) <= 4 else (0.072 if len(rows) <= 6 else 0.055)
    hdr_r = float(panel_cfg.get("header_ratio", def_hdr))
    outer = gridspec.GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=subspec,
        height_ratios=[hdr_r, 1.0 - hdr_r],
        hspace=float(panel_cfg.get("header_hspace", 0.16)),
    )
    _draw_header(fig, outer[0, 0], panel_cfg, title_x)
    gs_cols = gridspec.GridSpecFromSubplotSpec(
        1, len(scopes), subplot_spec=outer[1, 0], wspace=float(panel_cfg.get("scope_wspace", 0.11))
    )
    first_ax = None
    for c_idx, sc_pair in enumerate(scopes):
        ax_p = _draw_scope(
            fig,
            gs_cols[0, c_idx],
            c_idx,
            sc_pair,
            panel_cfg,
            cells,
            x_cfg,
            layout,
            len(scopes),
        )
        first_ax = ax_p if c_idx == 0 else first_ax
    if blocks and first_ax is not None:
        _draw_block_labels(
            fig,
            first_ax,
            blocks,
            layout,
            float(panel_cfg.get("block_label_x", 0.025)),
            top_inline=str(panel_cfg.get("block_style", "left_margin")) == "top_inline",
        )
