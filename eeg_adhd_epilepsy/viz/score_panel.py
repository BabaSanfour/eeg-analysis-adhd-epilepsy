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

from eeg_adhd_epilepsy.utils.artifacts import require_columns, require_key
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
    "fair": {"marker": "D", "ls": "None", "ms": 3.1, "mew": 0.75},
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
    require_columns(
        chance_df,
        (
            "cohort",
            "target",
            "matched",
            "scope",
            "kind",
            "search_variant",
            "counts_label",
            "highest_auc",
            "chance_p95",
            "above_chance",
        ),
        "chance_summary",
    )
    if int(chance_df["search_variant"].isna().sum()):
        raise ValueError("chance_summary column 'search_variant' contains missing values.")

    rows = list(require_key(panel_cfg, "rows", "score_panel"))
    scopes = [tuple(s) for s in require_key(panel_cfg, "scopes", "score_panel")]
    include_metadata = bool(require_key(panel_cfg, "include_metadata", "score_panel"))
    series_defs = _SERIES_ALL if include_metadata else _SERIES_EEG

    grouped = {
        key: grp
        for key, grp in chance_df.groupby(
            [
                chance_df["cohort"],
                chance_df["target"],
                chance_df["matched"].astype(bool),
                chance_df["scope"],
                chance_df["kind"],
                chance_df["search_variant"].astype(str),
            ],
            sort=False,
        )
    }

    cells: dict[tuple[int, str], list[tuple[Any, ...]]] = {}
    for r_i, spec in enumerate(rows):
        coh = spec.get("cohort")
        tgt = str(require_key(spec, "target", "score_row"))
        var = spec.get("variant")
        raw_skip = spec.get("scopes_not_run")
        skip = set(raw_skip) if raw_skip is not None else set()
        target_sv = "all" if var is None else str(var)
        for sc, _ in scopes:
            found: list[tuple[Any, ...]] = []
            if coh is not None and sc not in skip:
                for dy, is_mat, kind, s_name in series_defs:
                    key = (str(coh), tgt, is_mat, sc, kind, target_sv)
                    if key not in grouped:
                        raise KeyError(f"Missing chance_summary entry for {key}.")
                    sub = grouped[key]
                    if len(sub) != 1:
                        raise ValueError(
                            f"Expected 1 chance_summary row for {key}, found {len(sub)}."
                        )
                    found.append((dy, s_name, is_mat, kind, sub.iloc[0]))
            cells[(r_i, sc)] = found
    return scopes, cells


def _legend_line(style: Mapping[str, Any], label: str) -> mlines.Line2D:
    return mlines.Line2D([], [], **style, label=label)


def _draw_header(
    fig: Figure,
    subspec: SubplotSpec,
    panel_cfg: Mapping[str, Any],
    title_x: float,
    *,
    show_fair: bool,
) -> None:
    ax = fig.add_subplot(subspec)
    ax.axis("off")
    ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=[], yticks=[])
    raw_title = panel_cfg.get("title")
    if raw_title is not None and str(raw_title):
        ax.set_title(str(raw_title), x=title_x)
    if not bool(require_key(panel_cfg, "show_legend", "score_panel")):
        return

    series_labels = require_key(panel_cfg, "series_labels", "score_panel")
    legend_labels = require_key(panel_cfg, "legend_labels", "score_panel")
    inc_m = bool(require_key(panel_cfg, "include_metadata", "score_panel"))
    col = resolve_color(str(require_key(panel_cfg, "legend_marker_color", "score_panel")))
    ms = float(require_key(panel_cfg, "legend_marker_size", "score_panel"))
    mew_m = float(require_key(panel_cfg, "legend_matched_mew", "score_panel"))
    mew_u = float(require_key(panel_cfg, "legend_unmatched_mew", "score_panel"))
    handles: list[Any] = [
        _legend_line(
            _style("matched_eeg", col, ms=ms, mew=mew_m), str(series_labels["matched_eeg"])
        ),
        _legend_line(
            _style("unmatched_eeg", col, ms=ms, mew=mew_u), str(series_labels["unmatched_eeg"])
        ),
    ]
    if bool(require_key(panel_cfg, "legend_not_above_chance", "score_panel")):
        handles.append(
            _legend_line(
                _style("matched_eeg", INK_SEC, ms=ms, mew=mew_m),
                str(legend_labels["not_above_chance"]),
            )
        )
    if inc_m:
        handles.append(
            _legend_line(
                _style("matching_variables_only", COL_GREY, ms=ms),
                str(series_labels["matching_variables_only"]),
            )
        )
    handles.append(
        mpatches.Patch(
            fc=COL_PALE_GREY,
            ec=COL_LIGHT_GREY,
            lw=0.40,
            label=str(legend_labels["chance_95"]),
        )
    )
    if show_fair:
        fair_kw = {**_style("fair", INK, ms=3.0), "ls": "-", "lw": 0.85, "color": INK}
        handles.append(_legend_line(fair_kw, str(legend_labels["fair_95"])))
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(title_x, float(require_key(panel_cfg, "legend_bbox_y", "score_panel"))),
        ncol=len(handles),
        handlelength=1.0,
        handletextpad=0.32,
        columnspacing=1.0,
        borderpad=0.0,
        borderaxespad=0.0,
        labelcolor=INK_SEC,
    )


def _draw_point(
    axes: tuple[Axes, Axes, Axes],
    y: float,
    entry: tuple[Any, ...],
    color: str,
    *,
    show_fair: bool,
    color_dot_by_sig: bool,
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
            height=0.145,
            color=COL_PALE_GREY,
            edgecolor=COL_LIGHT_GREY,
            lw=0.35,
            zorder=1.6,
        )
    if show_fair and np.isfinite(f_auc := float(row.get("fair_auc", np.nan))):
        f_col = COL_GREY if kind == "metadata" else color
        lo, hi_ci = (
            float(row.get("fair_ci95_low", np.nan)),
            float(row.get("fair_ci95_high", np.nan)),
        )
        if np.isfinite(lo) and np.isfinite(hi_ci):
            ax_p.plot([lo, hi_ci], [y, y], color=f_col, lw=0.85, zorder=3.0)
        ax_p.plot(f_auc, y, **_style("fair", f_col), zorder=3.8)
    dot_col = color if (kind == "metadata" or not color_dot_by_sig or above) else INK_SEC
    z = 4.2 if kind == "metadata" else (4.6 if is_mat else 4.4)
    ax_p.plot(hi, y, **_style(s_name, dot_col), zorder=z)
    is_hi = kind == "descriptors" and above
    val_pt = font_pt("value")
    ax_a.text(
        0.50,
        y,
        f"{hi:.3f}",
        fontsize=val_pt,
        fontweight="bold" if is_hi else "normal",
        color=color if is_hi else INK_SEC,
        **_CTR,
    )
    raw_cnt = row["counts_label"]
    if raw_cnt is None or pd.isna(raw_cnt) or not str(raw_cnt).strip():
        raise ValueError("chance_summary row is missing required non-empty 'counts_label'.")
    cnt = str(raw_cnt).strip().replace(" / ", "/")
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
    *,
    show_fair: bool,
) -> Axes:
    scope, scope_lbl = scope_pair
    x_lo, x_hi, xticks, xticklabels = x_cfg
    rows = panel_cfg["rows"]
    raw_blocks = panel_cfg.get("blocks")
    blocks = raw_blocks if raw_blocks is not None else ()
    include_meta = bool(require_key(panel_cfg, "include_metadata", "score_panel"))
    y_pos, y_lim, inline_hdrs, divider_shift = layout
    dot_by_sig = bool(require_key(panel_cfg, "color_dot_by_sig", "score_panel"))
    top_hdr = next(
        (str(b["count_header"]) for b in blocks if int(b["start"]) == 0 and b.get("count_header")),
        str(require_key(panel_cfg, "count_header", "score_panel")),
    )
    ratios = list(require_key(panel_cfg, "col_width_ratios", "score_panel"))
    col_wspace = float(require_key(panel_cfg, "col_wspace", "score_panel"))
    sub_c = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=subspec, width_ratios=ratios, wspace=col_wspace
    )
    ax_p, ax_a, ax_n = (fig.add_subplot(sub_c[0, i]) for i in range(3))
    hdr_kw = {**_HDR, "fontsize": font_pt("base")}
    for ax_t, hdr in ((ax_a, "AUC"), (ax_n, top_hdr)):
        ax_t.set(xlim=(0.0, 1.0), ylim=y_lim, xticks=[], yticks=[])
        ax_t.axis("off")
        ax_t.text(0.50, 1.015, hdr, transform=ax_t.transAxes, **hdr_kw)
    for y_h, txt in inline_hdrs:
        ax_n.text(0.50, y_h, txt, **hdr_kw)
    ax_p.set(xlim=(x_lo, x_hi), ylim=y_lim, xticks=xticks)
    ax_p.axvline(0.50, color=COL_SLATE, ls="--", lw=0.65, zorder=1.0)
    ax_p.set_title(scope_lbl, fontsize=font_pt("subhead"), pad=4.0)
    for r_i, spec in enumerate(rows):
        y_b = y_pos[r_i]
        if r_i < len(rows) - 1:
            is_blk = bool(spec.get("block_after"))
            y_d = (y_b - 0.50 if is_blk else 0.5 * (y_b + y_pos[r_i + 1])) + divider_shift
            dc, dlw = (COL_LIGHT_GREY, 0.75) if is_blk else (COL_DIVIDER, 0.45)
            for ax_i in (ax_p, ax_a, ax_n):
                ax_i.axhline(y_d, color=dc, lw=dlw, zorder=0.5)
        entries = cells[(r_i, scope)]
        if not entries:
            _draw_not_run((ax_p, ax_a, ax_n), y_b, 0.5 * (x_lo + x_hi))
            continue
        col = resolve_color(str(require_key(spec, "color", "score_row")))
        for entry in entries:
            _draw_point(
                (ax_p, ax_a, ax_n),
                y_b + float(entry[0]),
                entry,
                col,
                show_fair=show_fair,
                color_dot_by_sig=dot_by_sig,
            )
    ax_p.set_xticklabels(xticklabels, color=INK)
    ax_p.tick_params(axis="x", pad=1.6, colors=INK)
    ax_p.spines["left"].set_visible(False)
    if c_idx == 0:
        mark_labels = panel_cfg.get("row_mark_labels")
        if mark_labels is not None and len(rows) == 1:
            yt, yl = [y_pos[0] + 0.24, y_pos[0]], [str(lbl) for lbl in mark_labels]
        else:
            yt = [y + (0.12 if not include_meta and not blocks else 0.0) for y in y_pos]
            yl = [str(r["label"]) for r in rows]
        ax_p.set_yticks(yt)
        ax_p.set_yticklabels(yl, fontsize=font_pt("label"), color=INK)
        ax_p.tick_params(axis="y", length=0.0, pad=3.5)
        if not bool(require_key(panel_cfg, "drop_chance_label", "score_panel")):
            ch_off = float(require_key(panel_cfg, "chance_y_offset", "score_panel"))
            ax_p.annotate(
                str(require_key(panel_cfg, "chance_label", "score_panel")),
                xy=(0.50, 0.0),
                xytext=(0.0, ch_off),
                **_CHANCE_KW,
            )
    else:
        ax_p.set_yticks([])
    if c_idx == n_scopes // 2:
        ax_p.set_xlabel(
            str(require_key(panel_cfg, "xlabel", "score_panel")),
            fontsize=font_pt(str(require_key(panel_cfg, "xlabel_role", "score_panel"))),
            color=INK,
            labelpad=float(require_key(panel_cfg, "xlabel_pad", "score_panel")),
        )
    return ax_p


def _compute_layout(
    panel_cfg: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    blocks: Sequence[Mapping[str, Any]],
    cells: Mapping[tuple[int, str], list[tuple[Any, ...]]],
    *,
    show_fair: bool,
) -> tuple[
    tuple[list[float], tuple[float, float], list[tuple[float, str]], float],
    tuple[float, float, list[float], list[str]],
]:
    include_meta = bool(require_key(panel_cfg, "include_metadata", "score_panel"))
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
        y_lim = (-0.18, 0.42) if len(rows) == 1 else (-0.32, top + 0.56)
        divider_shift = 0.12
    else:
        y_lim = (-0.55, top + 0.55)
        divider_shift = 0.0
    layout = (y_pos, y_lim, [(y_pos[s] + 0.56, h) for s, h in sorted(hdrs.items())], divider_shift)

    vals: list[float] = []
    for entries in cells.values():
        for _, _, _, kind, row in entries:
            vals.append(float(row["highest_auc"]))
            if kind == "descriptors" and np.isfinite(p95 := float(row["chance_p95"])):
                vals.append(p95)
            if show_fair:
                vals.extend(
                    float(v)
                    for k in ("fair_auc", "fair_ci95_low", "fair_ci95_high")
                    if np.isfinite(v := float(row.get(k, np.nan)))
                )
    if not vals:
        raise ValueError("Score panel resolved zero finite AUC values across all configured cells.")
    vmin, vmax = min(vals), max(vals)

    xlim_cfg = panel_cfg.get("xlim")
    if xlim_cfg is not None:
        x_lo, x_hi = float(xlim_cfg[0]), float(xlim_cfg[1])
    else:
        x_lo, x_hi = round(min(vmin, 0.485) - 0.016, 3), round(max(vmax, 0.705) + 0.016, 3)

    xticks_cfg = panel_cfg.get("xticks")
    if xticks_cfg is not None:
        ticks = [float(t) for t in xticks_cfg]
    else:
        ticks = (
            ([0.4] if vmin <= 0.405 else [])
            + [0.5, 0.6, 0.7]
            + [t for t, thr in ((0.8, 0.785), (0.9, 0.885)) if vmax >= thr]
        )

    xtick_lbls_cfg = panel_cfg.get("xticklabels")
    if xtick_lbls_cfg is not None:
        tick_labels = [str(lbl) for lbl in xtick_lbls_cfg]
    else:
        tick_labels = [f"{v:.1f}" for v in ticks]
    return layout, (x_lo, x_hi, ticks, tick_labels)


def _draw_block_labels(
    fig: Figure,
    first_ax: Axes,
    blocks: Sequence[Mapping[str, Any]],
    y_pos: Sequence[float],
    x_fig: float,
) -> None:
    trans = blended_transform_factory(fig.transFigure, first_ax.transData)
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
        y_mid = 0.5 * (y_pos[int(blk["start"])] + y_pos[int(blk["end"])])
        first_ax.text(x_fig, y_mid, str(blk["label"]), **kw)


def draw_score_panel(
    fig: Figure,
    subspec: SubplotSpec,
    panel_cfg: Mapping[str, Any],
    chance_df: pd.DataFrame,
    *,
    title_x: float = 0.0,
    show_fair: bool | None = None,
) -> None:
    """Draw a multi-column score panel directly from ``chance_df``."""
    raw_show_fair = panel_cfg.get("show_fair")
    use_fair = (
        (False if raw_show_fair is None else bool(raw_show_fair))
        if show_fair is None
        else show_fair
    )
    rows = list(require_key(panel_cfg, "rows", "score_panel"))
    raw_blocks = panel_cfg.get("blocks")
    blocks = list(raw_blocks) if raw_blocks is not None else []
    scopes, cells = resolve_score_panel_entries(panel_cfg, chance_df)
    layout, x_cfg = _compute_layout(panel_cfg, rows, blocks, cells, show_fair=use_fair)
    raw_hdr_r = panel_cfg.get("header_ratio")
    def_hdr = 0.088 if len(rows) <= 4 else (0.072 if len(rows) <= 6 else 0.055)
    hdr_r = def_hdr if raw_hdr_r is None else float(raw_hdr_r)
    outer = gridspec.GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=subspec,
        height_ratios=[hdr_r, 1.0 - hdr_r],
        hspace=float(require_key(panel_cfg, "header_hspace", "score_panel")),
    )
    _draw_header(fig, outer[0, 0], panel_cfg, title_x, show_fair=use_fair)
    gs_cols = gridspec.GridSpecFromSubplotSpec(
        1,
        len(scopes),
        subplot_spec=outer[1, 0],
        wspace=float(require_key(panel_cfg, "scope_wspace", "score_panel")),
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
            show_fair=use_fair,
        )
        first_ax = ax_p if c_idx == 0 else first_ax
    if blocks and first_ax is not None:
        _draw_block_labels(
            fig,
            first_ax,
            blocks,
            layout[0],
            float(require_key(panel_cfg, "block_label_x", "score_panel")),
        )
