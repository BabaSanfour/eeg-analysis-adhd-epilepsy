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
    resolve_color,
)

__all__ = ["draw_score_panel"]

_SCOPES = (
    ("EC_baseline", "Eyes closed"),
    ("EO_baseline", "Eyes open"),
    ("pooled", "Both eye states"),
)
_SERIES = (
    (+0.24, True, "descriptors", "matched_eeg"),
    (0.00, False, "descriptors", "unmatched_eeg"),
    (-0.24, False, "metadata", "covariates_only"),
)
_MARKERS: dict[str, dict[str, Any]] = {
    "matched_eeg": {"marker": "o", "ls": "None", "ms": 3.9, "mew": 0.40},
    "unmatched_eeg": {"marker": "o", "ls": "None", "ms": 3.7, "mew": 0.90},
    "covariates_only": {"marker": "s", "ls": "None", "ms": 3.5, "mew": 0.35},
    "fair": {"marker": "D", "ls": "None", "ms": 3.1, "mew": 0.75},
}
_CTR: dict[str, Any] = {"ha": "center", "va": "center"}
_HDR: dict[str, Any] = {
    "fontsize": 6.0,
    "fontweight": "bold",
    "color": INK_SEC,
    "ha": "center",
    "va": "bottom",
    "linespacing": 0.95,
    "clip_on": False,
}


def _style(series: str, color: str, *, ms: float | None = None) -> dict[str, Any]:
    st = {**_MARKERS[series], **({"ms": ms} if ms is not None else {})}
    face = (
        color if series == "matched_eeg" else (COL_GREY if series == "covariates_only" else SURFACE)
    )
    edge = SURFACE if series in ("matched_eeg", "covariates_only") else color
    return {**st, "mfc": face, "mec": edge}


def _cell_rows(indexed: pd.DataFrame, coh: str, tgt: str, scope: str) -> list[tuple[Any, ...]]:
    found = []
    for dy, is_mat, kind, s_name in _SERIES:
        key = (coh, tgt, is_mat, scope, kind)
        if key in indexed.index:
            hit = indexed.loc[key]
            row = hit.iloc[0] if isinstance(hit, pd.DataFrame) else hit
            found.append((dy, s_name, is_mat, kind, row))
    return found


def _draw_not_run(axes: tuple[Axes, Axes, Axes], y: float, x_mid: float) -> None:
    axes[0].text(x_mid, y, "not run", color=INK_SEC, style="italic", **_CTR)
    axes[1].text(0.50, y, "\u2014", color=INK_SEC, **_CTR)
    axes[2].text(0.50, y, "\u2014", color=INK_SEC, **_CTR)


def _draw_header(
    fig: Figure,
    subspec: SubplotSpec,
    title: str,
    title_x: float,
    *,
    show_fair: bool,
    mark_cov: bool,
) -> None:
    ax = fig.add_subplot(subspec)
    ax.axis("off")
    ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    if title:
        ax.set_title(title, x=title_x)
    items = (
        ("matched_eeg", INK, "EEG, matched"),
        ("unmatched_eeg", INK, "EEG, not matched"),
        ("covariates_only", COL_GREY, "Covariates only"),
    )
    handles: list[Any] = [
        mlines.Line2D([], [], **_style(s, c, ms=3.2), label=lbl) for s, c, lbl in items
    ]
    handles.append(
        mpatches.Patch(fc=COL_PALE_GREY, ec=COL_LIGHT_GREY, lw=0.40, label="Chance (95%)")
    )
    if show_fair:
        fair_kw = {**_style("fair", INK, ms=3.0), "ls": "-", "lw": 0.85, "color": INK}
        handles.append(mlines.Line2D([], [], **fair_kw, label="5-part fair (95% CI)"))
    if mark_cov:
        cov_kw = {"marker": r"$\dagger$", "ls": "None", "ms": 4.4, "color": INK_SEC, "mew": 0.25}
        handles.append(mlines.Line2D([], [], **cov_kw, label="Covariates as high"))
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(title_x, 1.02),
        ncol=len(handles),
        handlelength=1.0,
        handletextpad=0.32,
        columnspacing=0.90 if mark_cov else 1.0,
        borderpad=0.0,
        borderaxespad=0.0,
        labelcolor=INK_SEC,
    )


def _draw_point(
    axes: tuple[Axes, Axes, Axes],
    y: float,
    entry: tuple[Any, ...],
    color: str,
    cov_auc: float,
    *,
    show_fair: bool,
    mark_cov: bool,
) -> None:
    ax_p, ax_a, ax_n = axes
    _, s_name, is_mat, kind, row = entry
    hi = float(row["highest_auc"])
    p95 = float(row.get("chance_p95", np.nan)) if kind == "descriptors" else float("nan")
    above = bool(row.get("above_chance", False)) if kind == "descriptors" else False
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
    z = 4.2 if kind == "metadata" else (4.6 if is_mat else 4.4)
    ax_p.plot(hi, y, **_style(s_name, color), zorder=z)
    is_hi = kind == "descriptors" and above
    cov_ge = kind == "descriptors" and np.isfinite(cov_auc) and cov_auc >= hi - 1e-12
    txt = f"{hi:.3f}\u2020" if (mark_cov and cov_ge) else f"{hi:.3f}"
    ax_a.text(
        0.50,
        y,
        txt,
        fontsize=6.3,
        fontweight="bold" if is_hi else "normal",
        color=color if is_hi else INK_SEC,
        **_CTR,
    )
    cnt = f"{int(round(row['n_pos_best']))}/{int(round(row['n_neg_best']))}"
    ax_n.text(0.50, y, cnt, fontsize=6.3, color=INK_SEC if kind == "metadata" else INK, **_CTR)


def _row_positions(
    n_rows: int, blocks: Sequence[Mapping[str, Any]]
) -> tuple[list[float], tuple[float, float], list[tuple[float, str]]]:
    hdrs = {
        int(b["start"]): str(b["count_header"])
        for b in blocks
        if int(b["start"]) > 0 and b.get("count_header")
    }
    offsets, acc = [], 0.0
    for idx in range(n_rows):
        acc += 0.78 if idx in hdrs else 0.0
        offsets.append(acc)
    top = float(n_rows - 1) + acc
    y_pos = [top - float(idx) - offsets[idx] for idx in range(n_rows)]
    return y_pos, (-0.55, top + 0.55), [(y_pos[s] + 0.56, h) for s, h in sorted(hdrs.items())]


def _x_axis(
    cells: Mapping[tuple[int, str], list[tuple[Any, ...]]], *, show_fair: bool
) -> tuple[float, float, list[float]]:
    vals: list[float] = []
    for entries in cells.values():
        for _, _, _, kind, row in entries:
            vals.append(float(row["highest_auc"]))
            if kind == "descriptors" and np.isfinite(p95 := float(row.get("chance_p95", np.nan))):
                vals.append(p95)
            if show_fair:
                for k in ("fair_auc", "fair_ci95_low", "fair_ci95_high"):
                    if np.isfinite(v := float(row.get(k, np.nan))):
                        vals.append(v)
    vmin, vmax = (min(vals), max(vals)) if vals else (0.45, 0.75)
    x_lo, x_hi = round(min(vmin, 0.485) - 0.016, 3), round(max(vmax, 0.705) + 0.016, 3)
    ticks = ([0.4] if vmin <= 0.405 else []) + [0.5, 0.6, 0.7]
    ticks.extend(t for t, thr in ((0.8, 0.785), (0.9, 0.885)) if vmax >= thr)
    return x_lo, x_hi, ticks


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


def _draw_scope(
    fig: Figure,
    subspec: SubplotSpec,
    c_idx: int,
    scope_pair: tuple[str, str],
    panel_cfg: Mapping[str, Any],
    cells: Mapping[tuple[int, str], list[tuple[Any, ...]]],
    x_cfg: tuple[float, float, list[float]],
    layout: tuple[list[float], tuple[float, float], list[tuple[float, str]]],
    n_scopes: int,
    *,
    show_fair: bool,
) -> Axes:
    scope, scope_lbl = scope_pair
    x_lo, x_hi, xticks = x_cfg
    rows, blocks, (y_pos, y_lim, inline_hdrs) = (
        panel_cfg["rows"],
        panel_cfg.get("blocks", ()),
        layout,
    )
    mark_cov = bool(panel_cfg.get("mark_cov_ge_eeg", False))
    top_hdr = next(
        (str(b["count_header"]) for b in blocks if int(b["start"]) == 0 and b.get("count_header")),
        str(panel_cfg.get("count_header", "ADHD /\nnon-ADHD")),
    )
    ratios = list(panel_cfg.get("col_width_ratios", (1.76, 0.48, 0.76)))
    sub_c = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=subspec, width_ratios=ratios, wspace=0.05
    )
    ax_p, ax_a, ax_n = (fig.add_subplot(sub_c[0, i]) for i in range(3))
    for ax_t, hdr in ((ax_a, "AUC"), (ax_n, top_hdr)):
        ax_t.set(xlim=(0.0, 1.0), ylim=y_lim)
        ax_t.axis("off")
        ax_t.text(0.50, 1.015, hdr, transform=ax_t.transAxes, **_HDR)
    for y_h, txt in inline_hdrs:
        ax_n.text(0.50, y_h, txt, **_HDR)
    ax_p.set(xlim=(x_lo, x_hi), ylim=y_lim)
    ax_p.axvline(0.50, color=COL_SLATE, ls="--", lw=0.65, zorder=1.0)
    ax_p.set_title(scope_lbl, fontsize=6.6, pad=4.0)

    for r_i, spec in enumerate(rows):
        y_b = y_pos[r_i]
        if r_i < len(rows) - 1:
            is_blk = bool(spec.get("block_after"))
            y_d = y_b - 0.50 if is_blk else 0.5 * (y_b + y_pos[r_i + 1])
            for ax_i in (ax_p, ax_a, ax_n):
                ax_i.axhline(
                    y_d,
                    color=COL_LIGHT_GREY if is_blk else COL_DIVIDER,
                    lw=0.75 if is_blk else 0.45,
                    zorder=0.5,
                )
        entries = cells[(r_i, scope)]
        if not entries:
            _draw_not_run((ax_p, ax_a, ax_n), y_b, 0.5 * (x_lo + x_hi))
            continue
        col = resolve_color(str(spec["color"]))
        cov_auc = next(
            (float(r["highest_auc"]) for _, _, _, k, r in entries if k == "metadata"), float("nan")
        )
        for entry in entries:
            _draw_point(
                (ax_p, ax_a, ax_n),
                y_b + float(entry[0]),
                entry,
                col,
                cov_auc,
                show_fair=show_fair,
                mark_cov=mark_cov,
            )
        if not any(e[1] == "covariates_only" for e in entries) and not spec.get(
            "skip_cov_not_run_label"
        ):
            _draw_not_run((ax_p, ax_a, ax_n), y_b - 0.24, 0.5 * (x_lo + x_hi))

    _style_scope_axis(ax_p, c_idx, n_scopes, rows, y_pos, xticks)
    return ax_p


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
    use_fair = bool(panel_cfg.get("show_fair", False)) if show_fair is None else show_fair
    rows, blocks = list(panel_cfg["rows"]), list(panel_cfg.get("blocks", ()))
    scopes = [tuple(s) for s in panel_cfg.get("scopes", _SCOPES)]
    indexed = chance_df.set_index(["cohort", "target", "matched", "scope", "kind"])
    cells = {
        (r_i, sc): []
        if (spec.get("cohort") is None or sc in set(spec.get("scopes_not_run", ())))
        else _cell_rows(indexed, str(spec["cohort"]), str(spec["target"]), sc)
        for r_i, spec in enumerate(rows)
        for sc, _ in scopes
    }
    layout, x_cfg = _row_positions(len(rows), blocks), _x_axis(cells, show_fair=use_fair)
    hdr_r = 0.088 if len(rows) <= 4 else (0.072 if len(rows) <= 6 else 0.055)
    outer = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=subspec, height_ratios=[hdr_r, 1.0 - hdr_r], hspace=0.16
    )
    _draw_header(
        fig,
        outer[0, 0],
        str(panel_cfg.get("title", "")),
        title_x,
        show_fair=use_fair,
        mark_cov=bool(panel_cfg.get("mark_cov_ge_eeg", False)),
    )
    gs_cols = gridspec.GridSpecFromSubplotSpec(
        1, len(scopes), subplot_spec=outer[1, 0], wspace=0.11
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
        trans = blended_transform_factory(fig.transFigure, first_ax.transData)
        x_fig = float(panel_cfg.get("block_label_x", 0.025))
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
