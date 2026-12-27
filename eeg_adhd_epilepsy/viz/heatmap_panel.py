"""Split-block heatmaps and lower-triangle Spearman correlation panels."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from coco_pipe.viz import plot_heatmap
from matplotlib import colors as mcolors
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec

from eeg_adhd_epilepsy.viz import decoding_style as ds

_GRID_COLOR, _SPINE_COLOR = "#ECEFF3", "#B0B7C3"
_CONSISTENT_COHORTS = (
    "pooled_01_all_subjects_total",
    "pooled_03_no_autism_total",
    "pooled_07_epilepsy_only_total",
)
_EXTRA_FEATURE_CODES = ("rel_alpha", "r_squared", "fit_error", "kurtosis")
_FAMILY_GROUPS = (
    ("Band\npower", frozenset(("log_abs", "rel", "abs"))),
    ("Band\nratios", frozenset(("ratio",))),
    ("Aperiodic\nand peaks", frozenset(("aperiodic", "peaks", "fit_quality"))),
    ("Complexity\nand entropy", frozenset(("entropy", "fractal_complexity", "signal_dynamics"))),
)
_TILTED_DUAL_HEADERS = {
    "Neither epilepsy\nnor autism": (("Neither epilepsy", -0.70), ("nor autism", 2.95)),
}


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


def prepare_heatmap_data(
    panel_cfg: Mapping[str, Any], tables: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Prepare split-block heatmap arrays, masks, brackets, and audit rows."""
    descriptors = tables["unit_cross_scope_chance"].query("analysis_mode == 'descriptor'")
    catalog = tables["descriptor_catalog"].set_index("code_name")
    above_df = descriptors.loc[descriptors["above_chance"].astype(bool)]
    shared = set.intersection(
        *(set(above_df.loc[above_df["cohort"] == c, "unit_name"]) for c in _CONSISTENT_COHORTS)
    )
    consistent = [str(code) for code in catalog.index if str(code) in shared]
    all_codes, groups = [*consistent, *_EXTRA_FEATURE_CODES], list(panel_cfg["groups"])
    n_rows, n_cols, subfamilies = len(all_codes), len(groups), catalog["subfamily_code"]
    brackets = [
        (label, min(idxs), max(idxs), ds.INK)
        for label, sfs in _FAMILY_GROUPS
        if (idxs := [i for i, code in enumerate(consistent) if subfamilies[code] in sfs])
    ] + [("Other\nselected", len(consistent), n_rows - 1, ds.INK_SEC)]
    if str(panel_cfg["source"]) == "unit_cross_scope_chance":
        keys = [(g["cohort"], g["target"], code) for g in groups for code in all_codes]
        subset = (
            descriptors.set_index(["cohort", "target", "unit_name"]).reindex(keys).reset_index()
        )
        above_mask = subset["above_chance"].eq(True).to_numpy(bool).reshape(n_cols, n_rows).T
        col_mask, val_col = None, "highest_auc"
    else:
        freq_df = tables["sfs10_feature_freq"]
        freq_idx = freq_df.set_index(["group_id", "unit_name"])["fold_presence_pct"]
        chance_idx = tables["flat_sfs10_chance"].set_index(["cohort", "target"])["above_chance"]
        keys = [(str(g["group_id"]), code) for g in groups for code in all_codes]
        subset = freq_idx.reindex(keys, fill_value=0.0).reset_index()
        col_mask = chance_idx.loc[[(g["cohort"], g["target"]) for g in groups]].to_numpy(bool)
        above_mask, val_col = None, "fold_presence_pct"
    data = {
        "values": subset[val_col].to_numpy(float).reshape(n_cols, n_rows).T,
        "row_labels": [str(catalog["plain_name"][code]) for code in all_codes],
        "col_labels": [str(g["label"]) for g in groups],
        "above_chance_mask": above_mask,
        "column_above_mask": col_mask,
        "brackets": brackets,
        "split_row": len(consistent),
    }
    return data, subset.to_dict("records")


def draw_heatmap_panel(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], tables: Mapping[str, Any]
) -> None:
    """Render a configured split-block feature heatmap panel."""
    pos = subspec.get_position(fig)
    data, _ = prepare_heatmap_data(panel_cfg, tables)
    matrix, row_labels, col_labels = data["values"], data["row_labels"], data["col_labels"]
    cell_mask, col_mask = data["above_chance_mask"], data["column_above_mask"]
    brackets, split_row = data["brackets"], data["split_row"]
    n_rows, n_cols = matrix.shape
    block_sizes = [int(size) for size in panel_cfg["block_sizes"]]
    vmin, vmax = (float(val) for val in panel_cfg["vlim"])
    cmap_name, below_cmap = str(panel_cfg["cmap"]), panel_cfg["below_cmap"]
    x0, y0, total_w, total_h = float(pos.x0), float(pos.y0), float(pos.width), float(pos.height)
    fig_w, fig_h = fig.get_size_inches() * ds.MM_PER_INCH
    gap_frac = float(panel_cfg["block_gap_mm"]) / fig_w
    col_w = (total_w - gap_frac * (len(block_sizes) - 1)) / float(n_cols)
    axes, col_centers, cur_x, col_start = [], [], x0, 0
    for block_size in block_sizes:
        block_w, col_slice = block_size * col_w, slice(col_start, col_start + block_size)
        ax = fig.add_axes((cur_x, y0, block_w, total_h), facecolor=ds.SURFACE)
        if below_cmap is not None and col_mask is not None:
            cm = col_mask[None, col_slice]
            layers = [(cm, cmap_name), (~cm, str(below_cmap))]
        else:
            layers = [(cell_mask[:, col_slice], cmap_name)]
        sub_mat = matrix[:, col_slice]
        for mask_arr, cmap_key in layers:
            _draw_image(ax, np.where(mask_arr, sub_mat, np.nan), cmap_key, vmin, vmax)
        _draw_cell_grid(ax, n_rows, block_size, _GRID_COLOR, 0.38, 2.0)
        for idx in range(len(brackets) - 2):
            ax.axhline(brackets[idx][2] + 0.5, color=_SPINE_COLOR, lw=0.55, zorder=3.5)
        ax.axhline(split_row - 0.5, color=ds.COL_LIGHT_GREY, lw=0.75, zorder=3.8)
        for spine in ax.spines.values():
            spine.set(visible=True, linewidth=0.45, edgecolor=_SPINE_COLOR)
        ax.set(xticks=[], yticks=[])
        col_centers.extend(cur_x + (idx + 0.5) * col_w for idx in range(block_size))
        axes.append(ax)
        cur_x, col_start = cur_x + block_w + gap_frac, col_start + block_size

    base_fs, tick_fs = ds.font_pt("base"), ds.font_pt("tick")
    if bool(panel_cfg["show_row_labels"]):
        first_ax = axes[0]
        first_ax.set_yticks(np.arange(n_rows), labels=row_labels, fontsize=base_fs, color=ds.INK)
        first_ax.tick_params(axis="y", length=0.0, pad=1.4)
        scale = block_sizes[0] * col_w * fig_w
        bracket_x, label_x = (-float(off) / scale for off in panel_cfg["bracket_offsets_mm"])
        ds.draw_bracket_labels(
            first_ax, brackets, bracket_x, label_x, transform=first_ax.get_yaxis_transform()
        )
    hdr_colors = [
        ds.INK if (col_mask is None or bool(col_mask[i])) else ds.COL_GREY for i in range(n_cols)
    ]
    if str(panel_cfg["header_style"]) == "tilted":
        header_y = y0 + total_h + 1.15 / fig_h
        tilt_kw = dict(fontsize=tick_fs, va="bottom", rotation=45.0, rotation_mode="anchor")
        for col_idx, label in enumerate(col_labels):
            for text, dx_mm in _TILTED_DUAL_HEADERS.get(label, ((label, 0.0),)):
                fig.text(
                    col_centers[col_idx] + float(dx_mm) / fig_w,
                    header_y,
                    text,
                    color=hdr_colors[col_idx],
                    **tilt_kw,
                )
    else:
        col_start = 0
        for ax, block_size in zip(axes, block_sizes, strict=True):
            block_labels = col_labels[col_start : col_start + block_size]
            ax.set_xticks(
                np.arange(block_size),
                labels=block_labels,
                fontsize=tick_fs,
                linespacing=ds.LABEL_LINESPACING,
            )
            ax.tick_params(
                axis="x",
                length=1.6,
                width=0.45,
                pad=2.0,
                color=ds.INK_SEC,
                top=True,
                labeltop=True,
                bottom=False,
                labelbottom=False,
            )
            for tick_label, color in zip(
                ax.get_xticklabels(), hdr_colors[col_start : col_start + block_size], strict=True
            ):
                tick_label.set_color(color)
            col_start += block_size
    ds.draw_panel_title_and_colorbar(fig, panel_cfg, cmap_name, (vmin, vmax))


def prepare_correlation_data(
    panel_cfg: Mapping[str, Any], tables: Mapping[str, Any]
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Compute pairwise descriptor Spearman correlation matrix and lower-triangle audit rows."""
    order = [str(gid) for gid in panel_cfg["group_order"]]
    descriptors = tables["unit_cross_scope_chance"].query("analysis_mode == 'descriptor'")
    pivoted = descriptors.pivot(index="unit_name", columns="group_id", values="highest_auc")
    matrix = pivoted.corr(method="spearman").loc[order, order].to_numpy(float)
    rows = [
        {"group_1": order[r], "group_2": order[c], "spearman_rho": float(matrix[r, c])}
        for r in range(1, len(order))
        for c in range(r)
    ]
    return matrix, rows


def draw_correlation_panel(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], tables: Mapping[str, Any]
) -> None:
    """Render a lower-triangle Spearman correlation heatmap panel."""
    pos = subspec.get_position(fig)
    matrix, _ = prepare_correlation_data(panel_cfg, tables)
    cmap_name, vlim = "rho_rose_navy", (-0.80, 0.80)
    vmin, vmax = vlim
    n_tri, norm = matrix.shape[0] - 1, mcolors.TwoSlopeNorm(0.0, vmin, vmax)
    lower = np.tril(matrix[1:, :-1])
    lower[np.triu_indices(n_tri, 1)] = np.nan
    box = (float(pos.x0), float(pos.y0), float(pos.width), float(pos.height))
    ax = fig.add_axes(box, facecolor=ds.SURFACE)
    cmap = _draw_image(
        ax,
        lower,
        cmap_name,
        vmin,
        vmax,
        center=0.0,
        xtick_ha="center",
        x_labels=panel_cfg["x_labels"],
        y_labels=panel_cfg["y_labels"],
        xtick_rotation=0,
    )
    _draw_cell_grid(ax, n_tri, n_tri, ds.SURFACE, 0.70, 2.2)
    ax.plot([-0.5, 4.5], [3.5, 3.5], color=ds.COL_LIGHT_GREY, lw=0.7)
    base_fs, tick_fs = ds.font_pt("base"), ds.font_pt("tick")
    cell_kw = {"fontsize": base_fs, "ha": "center", "va": "center", "zorder": 4.2}
    for row_idx, col_idx in zip(*np.where(np.isfinite(lower)), strict=True):
        val = float(lower[row_idx, col_idx])
        red, green, blue = cmap(norm(float(np.clip(val, vmin, vmax))))[:3]
        color = ds.SURFACE if 0.299 * red + 0.587 * green + 0.114 * blue < 0.48 else ds.INK
        text = f"\u2212{abs(val):.2f}" if val < -0.005 else f"{abs(val):.2f}"
        ax.text(col_idx, row_idx, text, color=color, **cell_kw)
    ax.set_yticklabels(
        ax.get_yticklabels(), fontsize=base_fs, color=ds.INK, linespacing=ds.LABEL_LINESPACING
    )
    ax.set_xticklabels(
        ax.get_xticklabels(),
        fontsize=tick_fs,
        color=ds.INK,
        va="top",
        linespacing=ds.LABEL_LINESPACING,
    )
    ax.tick_params(axis="both", length=1.6, width=0.50, pad=1.5, colors=ds.INK)
    ax.spines[["top", "right"]].set_visible(False)
    for name in ("left", "bottom"):
        ax.spines[name].set(linewidth=0.50, edgecolor=ds.INK_SEC)
    ds.draw_panel_title_and_colorbar(fig, panel_cfg, cmap_name, vlim)
