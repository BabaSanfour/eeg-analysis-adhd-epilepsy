"""Generic multi-column score panel for matched EEG, unmatched EEG, and covariates-only AUC."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import numpy as np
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
    resolve_color,
)

__all__ = ["draw_score_panel"]

_SERIES_MARKERS: dict[str, dict[str, Any]] = {
    "matched_eeg": {"marker": "o", "linestyle": "None", "markersize": 3.9, "markeredgewidth": 0.40},
    "unmatched_eeg": {
        "marker": "o",
        "linestyle": "None",
        "markersize": 3.7,
        "markeredgewidth": 0.90,
    },
    "covariates_only": {
        "marker": "s",
        "linestyle": "None",
        "markersize": 3.5,
        "markeredgewidth": 0.35,
    },
    "fair": {"marker": "D", "linestyle": "None", "markersize": 3.1, "markeredgewidth": 0.75},
}


def _series_style(series: str, color: str, *, markersize: float | None = None) -> dict[str, Any]:
    style = dict(_SERIES_MARKERS[series])
    if markersize is not None:
        style["markersize"] = markersize
    face = (
        color if series == "matched_eeg" else (COL_GREY if series == "covariates_only" else SURFACE)
    )
    edge = SURFACE if series in ("matched_eeg", "covariates_only") else color
    return {**style, "markerfacecolor": face, "markeredgecolor": edge}


def _draw_not_run(axes: tuple[Axes, Axes, Axes], y_pos: float, x_mid: float) -> None:
    ax_p, ax_a, ax_n = axes
    ax_p.text(x_mid, y_pos, "not run", color=INK_SEC, style="italic", ha="center", va="center")
    ax_a.text(0.50, y_pos, "\u2014", color=INK_SEC, ha="center", va="center")
    ax_n.text(0.50, y_pos, "\u2014", color=INK_SEC, ha="center", va="center")


def _draw_score_header(
    fig: Figure,
    subspec: SubplotSpec,
    title: str,
    title_x: float,
    *,
    show_fair: bool,
    mark_cov_ge_eeg: bool,
) -> None:
    ax_hdr = fig.add_subplot(subspec)
    ax_hdr.axis("off")
    ax_hdr.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    if title:
        ax_hdr.set_title(title, x=title_x)
    handles: list[Any] = [
        mlines.Line2D([], [], **_series_style(s, col, markersize=3.2), label=lbl)
        for s, col, lbl in (
            ("matched_eeg", INK, "EEG, matched"),
            ("unmatched_eeg", INK, "EEG, not matched"),
            ("covariates_only", COL_GREY, "Covariates only"),
        )
    ] + [
        mpatches.Patch(
            facecolor=COL_PALE_GREY, edgecolor=COL_LIGHT_GREY, lw=0.40, label="Chance (95%)"
        )
    ]
    if show_fair:
        fair_kw = {**_series_style("fair", INK, markersize=3.0), "linestyle": "-", "lw": 0.85}
        handles.append(mlines.Line2D([], [], **fair_kw, color=INK, label="5-part fair (95% CI)"))
    if mark_cov_ge_eeg:
        handles.append(
            mlines.Line2D(
                [],
                [],
                marker=r"$\dagger$",
                ls="None",
                ms=4.4,
                color=INK_SEC,
                mew=0.25,
                label="Covariates as high",
            )
        )
    ax_hdr.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(title_x, 1.02),
        ncol=len(handles),
        handlelength=1.0,
        handletextpad=0.32,
        columnspacing=0.90 if mark_cov_ge_eeg else 1.0,
        borderpad=0.0,
        borderaxespad=0.0,
        labelcolor=INK_SEC,
    )


def _draw_series_point(
    axes: tuple[Axes, Axes, Axes],
    y_pos: float,
    entry: Mapping[str, Any],
    color: str,
    *,
    show_fair: bool,
    mark_cov_ge_eeg: bool,
) -> None:
    ax_p, ax_a, ax_n = axes
    hi_auc, chance_p95 = float(entry["highest_auc"]), float(entry["chance_p95"])
    kind, above = str(entry["kind"]), bool(entry["above_chance"])

    if kind == "descriptors" and np.isfinite(chance_p95) and chance_p95 > 0.50:
        ax_p.barh(
            y_pos,
            chance_p95 - 0.50,
            left=0.50,
            height=0.145,
            color=COL_PALE_GREY,
            edgecolor=COL_LIGHT_GREY,
            lw=0.35,
            zorder=1.6,
        )
    if show_fair and np.isfinite(entry["fair_auc"]):
        f_col = COL_GREY if kind == "metadata" else color
        if np.isfinite(entry["fair_ci95_low"]) and np.isfinite(entry["fair_ci95_high"]):
            ax_p.plot(
                [entry["fair_ci95_low"], entry["fair_ci95_high"]],
                [y_pos, y_pos],
                color=f_col,
                lw=0.85,
                zorder=3.0,
            )
        ax_p.plot(entry["fair_auc"], y_pos, **_series_style("fair", f_col), zorder=3.8)

    zorder = 4.2 if kind == "metadata" else (4.6 if entry["matched"] else 4.4)
    ax_p.plot(hi_auc, y_pos, **_series_style(str(entry["series"]), color), zorder=zorder)

    is_hi = kind == "descriptors" and above
    txt = (
        f"{hi_auc:.3f}\u2020" if (mark_cov_ge_eeg and entry.get("cov_ge_eeg")) else f"{hi_auc:.3f}"
    )
    ax_a.text(
        0.50,
        y_pos,
        txt,
        fontsize=6.3,
        fontweight="bold" if is_hi else "normal",
        color=color if is_hi else INK_SEC,
        ha="center",
        va="center",
    )
    ax_n.text(
        0.50,
        y_pos,
        f"{int(round(entry['n_pos_best']))}/{int(round(entry['n_neg_best']))}",
        fontsize=6.3,
        color=INK_SEC if kind == "metadata" else INK,
        ha="center",
        va="center",
    )


def _compute_x_axis(
    panel_data: Mapping[str, Any], *, show_fair: bool
) -> tuple[float, float, list[float]]:
    vals: list[float] = []
    for entries in panel_data["cells"].values():
        for entry in entries:
            vals.append(float(entry["highest_auc"]))
            if entry["kind"] == "descriptors" and np.isfinite(entry["chance_p95"]):
                vals.append(float(entry["chance_p95"]))
            if show_fair:
                vals.extend(
                    float(entry[k])
                    for k in ("fair_auc", "fair_ci95_low", "fair_ci95_high")
                    if np.isfinite(entry[k])
                )
    vmin, vmax = (min(vals), max(vals)) if vals else (0.45, 0.75)
    x_lo, x_hi = round(min(vmin, 0.485) - 0.016, 3), round(max(vmax, 0.705) + 0.016, 3)
    ticks = ([0.4] if vmin <= 0.405 else []) + [0.5, 0.6, 0.7]
    ticks.extend(t for t, thr in ((0.8, 0.785), (0.9, 0.885)) if vmax >= thr)
    return x_lo, x_hi, ticks


def _row_positions(
    n_rows: int, blocks: Sequence[Mapping[str, Any]]
) -> tuple[list[float], tuple[float, float], list[tuple[float, str]]]:
    """Compute row y-centres, axis y-limits, and any inline per-block count headers."""
    hdr_by_start = {
        int(b["start"]): str(b["count_header"])
        for b in blocks
        if int(b["start"]) > 0 and b.get("count_header")
    }
    gap = 0.78
    offsets: list[float] = []
    acc = 0.0
    for idx in range(n_rows):
        if idx in hdr_by_start:
            acc += gap
        offsets.append(acc)
    top = float(n_rows - 1) + acc
    y_pos = [top - float(idx) - offsets[idx] for idx in range(n_rows)]
    inline_hdrs = [(y_pos[s] + 0.56, hdr) for s, hdr in sorted(hdr_by_start.items())]
    return y_pos, (-0.55, top + 0.55), inline_hdrs


def _style_scope_axis(
    ax_p: Axes,
    c_idx: int,
    n_scopes: int,
    rows: Sequence[Mapping[str, Any]],
    y_pos: Sequence[float],
    xticks: Sequence[float],
) -> None:
    ax_p.set_xticks(xticks)
    ax_p.set_xticklabels([f"{v:.1f}" for v in xticks], color=INK)
    ax_p.tick_params(axis="x", pad=1.6, colors=INK)
    ax_p.spines["left"].set_visible(False)
    if c_idx == 0:
        ax_p.set_yticks(list(y_pos))
        ax_p.set_yticklabels([str(r["label"]) for r in rows], fontsize=6.4, color=INK)
        ax_p.tick_params(axis="y", length=0.0, pad=3.5)
        ax_p.annotate(
            "Chance",
            xy=(0.50, 0.0),
            xycoords=("data", "axes fraction"),
            xytext=(0.0, -13.5),
            textcoords="offset points",
            color=INK_SEC,
            ha="center",
            va="top",
            annotation_clip=False,
        )
    else:
        ax_p.set_yticks([])
    if c_idx == n_scopes // 2:
        ax_p.set_xlabel("AUC per child", color=INK, labelpad=2.2)


def _draw_column_headers(
    ax_a: Axes,
    ax_n: Axes,
    y_lim: tuple[float, float],
    top_count_hdr: str,
    inline_hdrs: Sequence[tuple[float, str]],
) -> None:
    for ax_t, hdr in ((ax_a, "AUC"), (ax_n, top_count_hdr)):
        ax_t.set(xlim=(0.0, 1.0), ylim=y_lim)
        ax_t.axis("off")
        ax_t.text(
            0.50,
            1.015,
            hdr,
            transform=ax_t.transAxes,
            fontsize=6.0,
            fontweight="bold",
            color=INK_SEC,
            ha="center",
            va="bottom",
            linespacing=0.95,
            clip_on=False,
        )
    for y_hdr, hdr_txt in inline_hdrs:
        ax_n.text(
            0.50,
            y_hdr,
            hdr_txt,
            fontsize=6.0,
            fontweight="bold",
            color=INK_SEC,
            ha="center",
            va="bottom",
            linespacing=0.95,
            clip_on=False,
        )


def _draw_scope_column(
    fig: Figure,
    subspec: SubplotSpec,
    c_idx: int,
    scope_pair: tuple[str, str],
    panel_data: Mapping[str, Any],
    x_cfg: tuple[float, float, list[float]],
    row_layout: tuple[list[float], tuple[float, float], list[tuple[float, str]]],
    *,
    show_fair: bool,
) -> Axes:
    scope, scope_lbl = scope_pair
    x_lo, x_hi, xticks = x_cfg
    rows: Sequence[Mapping[str, Any]] = panel_data["rows"]
    blocks: Sequence[Mapping[str, Any]] = panel_data.get("blocks", ())
    y_pos, y_lim, inline_hdrs = row_layout
    mark_cov = bool(panel_data.get("mark_cov_ge_eeg", False))
    top_count_hdr = next(
        (str(b["count_header"]) for b in blocks if int(b["start"]) == 0 and b.get("count_header")),
        str(panel_data.get("count_header", "ADHD /\nnon-ADHD")),
    )
    ratios = list(panel_data.get("col_width_ratios", (1.76, 0.48, 0.76)))

    sub_c = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=subspec, width_ratios=ratios, wspace=0.05
    )
    ax_p, ax_a, ax_n = (fig.add_subplot(sub_c[0, i]) for i in range(3))
    _draw_column_headers(ax_a, ax_n, y_lim, top_count_hdr, inline_hdrs)
    ax_p.set(xlim=(x_lo, x_hi), ylim=y_lim)
    ax_p.axvline(0.50, color=COL_SLATE, ls="--", lw=0.65, zorder=1.0)
    ax_p.set_title(scope_lbl, fontsize=6.6, pad=4.0)

    for r_idx, spec in enumerate(rows):
        y_base = y_pos[r_idx]
        if r_idx < len(rows) - 1:
            is_blk = bool(spec.get("block_after"))
            div_col, div_lw = (COL_LIGHT_GREY, 0.75) if is_blk else (COL_DIVIDER, 0.45)
            y_div = y_base - 0.50 if is_blk else 0.5 * (y_base + y_pos[r_idx + 1])
            for ax_i in (ax_p, ax_a, ax_n):
                ax_i.axhline(y_div, color=div_col, lw=div_lw, zorder=0.5)
        entries = panel_data["cells"][(r_idx, scope)]
        if not entries:
            _draw_not_run((ax_p, ax_a, ax_n), y_base, 0.5 * (x_lo + x_hi))
            continue
        col_grp = resolve_color(str(spec["color"]))
        for entry in entries:
            _draw_series_point(
                (ax_p, ax_a, ax_n),
                y_base + float(entry["dy"]),
                entry,
                col_grp,
                show_fair=show_fair,
                mark_cov_ge_eeg=mark_cov,
            )
        if not any(e["series"] == "covariates_only" for e in entries) and not spec.get(
            "skip_cov_not_run_label"
        ):
            _draw_not_run((ax_p, ax_a, ax_n), y_base - 0.24, 0.5 * (x_lo + x_hi))

    _style_scope_axis(ax_p, c_idx, len(panel_data["scopes"]), rows, y_pos, xticks)
    return ax_p


def _draw_block_labels(
    fig: Figure,
    ax_p: Axes,
    y_pos: Sequence[float],
    blocks: Sequence[Mapping[str, Any]],
    x_fig: float,
) -> None:
    trans = blended_transform_factory(fig.transFigure, ax_p.transData)
    for blk in blocks:
        y_mid = 0.5 * (y_pos[int(blk["start"])] + y_pos[int(blk["end"])])
        ax_p.text(
            x_fig,
            y_mid,
            str(blk["label"]),
            transform=trans,
            fontweight="bold",
            color=INK,
            ha="left",
            va="center",
            linespacing=1.08,
            clip_on=False,
        )


def draw_score_panel(
    fig: Figure,
    subspec: SubplotSpec,
    panel_data: Mapping[str, Any],
    *,
    title_x: float = 0.0,
    show_fair: bool | None = None,
) -> None:
    """Draw a multi-column score panel from precomputed ``panel_data``."""
    use_fair = bool(panel_data.get("show_fair", False)) if show_fair is None else show_fair
    n_rows = len(panel_data["rows"])
    blocks = panel_data.get("blocks", ())
    row_layout = _row_positions(n_rows, blocks)
    hdr_ratio = 0.088 if n_rows <= 4 else (0.072 if n_rows <= 6 else 0.055)
    outer = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=subspec, height_ratios=[hdr_ratio, 1.0 - hdr_ratio], hspace=0.16
    )
    _draw_score_header(
        fig,
        outer[0, 0],
        str(panel_data.get("title", "")),
        title_x,
        show_fair=use_fair,
        mark_cov_ge_eeg=bool(panel_data.get("mark_cov_ge_eeg", False)),
    )
    x_cfg = _compute_x_axis(panel_data, show_fair=use_fair)
    scopes: Sequence[tuple[str, str]] = panel_data["scopes"]
    gs_cols = gridspec.GridSpecFromSubplotSpec(
        1, len(scopes), subplot_spec=outer[1, 0], wspace=0.11
    )
    first_ax: Axes | None = None
    for c_idx, scope_pair in enumerate(scopes):
        ax_p = _draw_scope_column(
            fig,
            gs_cols[0, c_idx],
            c_idx,
            scope_pair,
            panel_data,
            x_cfg,
            row_layout,
            show_fair=use_fair,
        )
        if c_idx == 0:
            first_ax = ax_p
    if blocks and first_ax is not None:
        _draw_block_labels(
            fig,
            first_ax,
            row_layout[0],
            blocks,
            float(panel_data.get("block_label_x", 0.025)),
        )
