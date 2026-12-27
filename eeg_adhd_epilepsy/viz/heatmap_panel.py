"""Split-block heatmaps and lower-triangle Spearman correlation panels."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.viz import plot_heatmap
from matplotlib import colors as mcolors
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec

from eeg_adhd_epilepsy.viz import decoding_style as ds
from eeg_adhd_epilepsy.viz import panel_parts as pp


def _draw_image(
    ax: Axes, array: np.ndarray, cmap_name: str, vmin: float, vmax: float, **kwargs: Any
) -> Any:
    cmap = ds.resolve_heatmap_cmap(cmap_name).with_extremes(bad=(0, 0, 0, 0))
    plot_heatmap(
        array, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, colorbar=False, origin="upper", **kwargs
    )
    ax.images[-1].set_interpolation("nearest")
    return cmap


def _draw_cell_grid(
    ax: Axes, n_rows: int, n_cols: int, color: str, linewidth: float, zorder: float
) -> None:
    ax.set_xticks(np.arange(-0.5, n_cols, 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1.0), minor=True)
    ax.grid(which="minor", color=color, linewidth=linewidth, zorder=zorder)
    ax.tick_params(which="minor", length=0.0)


def draw_heatmap_panel(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], panel_df: pd.DataFrame
) -> None:
    """Render a configured split-block feature heatmap panel from precomputed ``panel_df``."""
    pos, groups = subspec.get_position(fig), list(panel_cfg["groups"])
    n_cols = len(groups)
    n_rows = len(panel_df) // n_cols
    first = panel_df.iloc[:n_rows]
    subfamilies = first["subfamily_code"].astype(str).tolist()
    split_row = int(first["is_consistent"].astype(bool).sum())
    brackets = [
        (str(spec["label"]), min(idxs), max(idxs), ds.INK)
        for spec in panel_cfg["family_brackets"]
        if (idxs := [i for i in range(split_row) if subfamilies[i] in set(spec["subfamilies"])])
    ]
    if split_row < n_rows:
        brackets.append((str(panel_cfg["extra_bracket_label"]), split_row, n_rows - 1, ds.INK_SEC))
    matrix = panel_df[str(panel_cfg["value_col"])].to_numpy(float).reshape(n_cols, n_rows).T
    has_below = "below_cmap" in panel_cfg
    col_mask = panel_df.iloc[::n_rows]["sfs10_above_chance"].to_numpy(bool) if has_below else None
    cell_mask = (
        None
        if has_below
        else panel_df["above_chance"].eq(True).to_numpy(bool).reshape(n_cols, n_rows).T
    )
    block_sizes = [int(size) for size in panel_cfg["block_sizes"]]
    vmin, vmax = (float(val) for val in panel_cfg["vlim"])
    cmap_name, spine_color = str(panel_cfg["cmap"]), "#B0B7C3"
    x0, y0, total_w, total_h = float(pos.x0), float(pos.y0), float(pos.width), float(pos.height)
    fig_w, fig_h = fig.get_size_inches() * ds.MM_PER_INCH
    gap_frac = float(panel_cfg["block_gap_mm"]) / fig_w
    col_w = (total_w - gap_frac * (len(block_sizes) - 1)) / float(n_cols)
    axes, col_centers, cur_x, col_start = [], [], x0, 0
    for block_size in block_sizes:
        block_w, col_slice = block_size * col_w, slice(col_start, col_start + block_size)
        ax = fig.add_axes((cur_x, y0, block_w, total_h), facecolor=ds.SURFACE)
        if has_below:
            cm = col_mask[None, col_slice]
            layers = [(cm, cmap_name), (~cm, str(panel_cfg["below_cmap"]))]
        else:
            layers = [(cell_mask[:, col_slice], cmap_name)]
        for mask_arr, cmap_key in layers:
            _draw_image(ax, np.where(mask_arr, matrix[:, col_slice], np.nan), cmap_key, vmin, vmax)
        _draw_cell_grid(ax, n_rows, block_size, "#ECEFF3", 0.38, 2.0)
        for idx in range(len(brackets) - 2):
            ax.axhline(brackets[idx][2] + 0.5, color=spine_color, lw=0.55, zorder=3.5)
        ax.axhline(split_row - 0.5, color=ds.COL_LIGHT_GREY, lw=0.75, zorder=3.8)
        for spine in ax.spines.values():
            spine.set(visible=True, linewidth=0.45, edgecolor=spine_color)
        ax.set(xticks=[], yticks=[])
        col_centers.extend(cur_x + (idx + 0.5) * col_w for idx in range(block_size))
        axes.append(ax)
        cur_x, col_start = cur_x + block_w + gap_frac, col_start + block_size

    base_fs, tick_fs = ds.font_pt("base"), ds.font_pt("tick")
    if bool(panel_cfg["show_row_labels"]):
        first_ax = axes[0]
        row_labels = first["plain_name"].astype(str).tolist()
        first_ax.set_yticks(np.arange(n_rows), labels=row_labels, fontsize=base_fs, color=ds.INK)
        first_ax.tick_params(axis="y", length=0.0, pad=1.4)
        scale = block_sizes[0] * col_w * fig_w
        bx, lx = (-float(off) / scale for off in panel_cfg["bracket_offsets_mm"])
        pp.draw_bracket_labels(first_ax, brackets, bx, lx, transform=first_ax.get_yaxis_transform())
    hdr_colors = [
        ds.INK if (col_mask is None or bool(col_mask[i])) else ds.COL_GREY for i in range(n_cols)
    ]
    if str(panel_cfg["header_style"]) == "tilted":
        header_y = y0 + total_h + 1.15 / fig_h
        tilt_kw = dict(fontsize=tick_fs, va="bottom", rotation=45.0, rotation_mode="anchor")
        for col_idx, group in enumerate(groups):
            lines = (
                [(str(t), float(dx)) for t, dx in group["tilted_lines"]]
                if "tilted_lines" in group
                else [(str(group["label"]), 0.0)]
            )
            for text, dx_mm in lines:
                cx = col_centers[col_idx] + dx_mm / fig_w
                fig.text(cx, header_y, text, color=hdr_colors[col_idx], **tilt_kw)
    else:
        col_labels, col_start = [str(g["label"]) for g in groups], 0
        tp = dict(axis="x", length=1.6, width=0.45, pad=2.0, color=ds.INK_SEC)
        tp |= dict(top=True, labeltop=True, bottom=False, labelbottom=False)
        for ax, bsize in zip(axes, block_sizes, strict=True):
            lbls = col_labels[col_start : col_start + bsize]
            ax.set_xticks(
                np.arange(bsize), labels=lbls, fontsize=tick_fs, linespacing=ds.LABEL_LINESPACING
            )
            ax.tick_params(**tp)
            for tl, col in zip(
                ax.get_xticklabels(), hdr_colors[col_start : col_start + bsize], strict=True
            ):
                tl.set_color(col)
            col_start += bsize
    pp.draw_panel_title_and_colorbar(fig, panel_cfg, cmap_name, (vmin, vmax))


def draw_correlation_panel(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], panel_df: pd.DataFrame
) -> None:
    """Render a lower-triangle Spearman correlation heatmap panel from ``panel_df``."""
    pos, cmap_name = subspec.get_position(fig), str(panel_cfg["cmap"])
    vmin, vmax = (float(val) for val in panel_cfg["vlim"])
    n_tri, norm = len(panel_cfg["group_order"]) - 1, mcolors.TwoSlopeNorm(0.0, vmin, vmax)
    lower = np.full((n_tri, n_tri), np.nan, dtype=float)
    lower[np.tril_indices(n_tri)] = panel_df["spearman_rho"].to_numpy(float)
    ax = fig.add_axes(pos, facecolor=ds.SURFACE)
    hm_kw = dict(center=0.0, xtick_ha="center", xtick_rotation=0)
    hm_kw |= dict(x_labels=panel_cfg["x_labels"], y_labels=panel_cfg["y_labels"])
    cmap = _draw_image(ax, lower, cmap_name, vmin, vmax, **hm_kw)
    _draw_cell_grid(ax, n_tri, n_tri, ds.SURFACE, 0.70, 2.2)
    if "split_after" in panel_cfg:
        split = int(panel_cfg["split_after"])
        ax.plot([-0.5, split + 0.5], [split - 0.5, split - 0.5], color=ds.COL_LIGHT_GREY, lw=0.7)
    base_fs, tick_fs = ds.font_pt("base"), ds.font_pt("tick")
    cell_kw = {"fontsize": base_fs, "ha": "center", "va": "center", "zorder": 4.2}
    for row_idx, col_idx in zip(*np.where(np.isfinite(lower)), strict=True):
        val = float(lower[row_idx, col_idx])
        r, g, b = cmap(norm(float(np.clip(val, vmin, vmax))))[:3]
        color = ds.SURFACE if 0.299 * r + 0.587 * g + 0.114 * b < 0.48 else ds.INK
        lbl = f"\u2212{abs(val):.2f}" if val < -0.005 else f"{abs(val):.2f}"
        ax.text(col_idx, row_idx, lbl, color=color, **cell_kw)
    ls_kw = dict(color=ds.INK, linespacing=ds.LABEL_LINESPACING)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=base_fs, **ls_kw)
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=tick_fs, va="top", **ls_kw)
    ax.tick_params(axis="both", length=1.6, width=0.50, pad=1.5, colors=ds.INK)
    ax.spines[["top", "right"]].set_visible(False)
    for name in ("left", "bottom"):
        ax.spines[name].set(linewidth=0.50, edgecolor=ds.INK_SEC)
    pp.draw_panel_title_and_colorbar(fig, panel_cfg, cmap_name, (vmin, vmax))
