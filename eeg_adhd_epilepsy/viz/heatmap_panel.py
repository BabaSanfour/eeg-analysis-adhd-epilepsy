"""Split-block heatmaps and lower-triangle Spearman panels for attribution figures."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from coco_pipe.viz import plot_heatmap
from matplotlib import colors as mcolors
from matplotlib import patches as mpatches
from matplotlib import pyplot as plt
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
    ("Complexity", frozenset(("entropy", "fractal_complexity", "signal_dynamics"))),
)
_TILTED_DUAL_HEADERS = {
    "Neither epilepsy\nnor autism": (("Neither epilepsy", -0.70), ("nor autism", 2.95)),
}
_HORIZ_HDR_KW = dict(
    xytext=(0, 3.2),
    textcoords="offset points",
    ha="center",
    va="bottom",
    linespacing=0.84,
    annotation_clip=False,
)


def _draw_image(
    ax: Axes, arr: np.ndarray, cmap_name: str, vmin: float, vmax: float, **kw: Any
) -> Any:
    cmap = ds.resolve_heatmap_cmap(cmap_name).with_extremes(bad=(0, 0, 0, 0))
    plot_heatmap(arr, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, colorbar=False, origin="upper", **kw)
    ax.images[-1].set_interpolation("nearest")
    return cmap


def _draw_cell_grid(
    ax: Axes, n_rows: int, n_cols: int, color: str, lw: float, zorder: float
) -> None:
    ax.set_xticks(np.arange(-0.5, n_cols, 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1.0), minor=True)
    ax.grid(which="minor", color=color, linewidth=lw, zorder=zorder)
    ax.tick_params(which="minor", length=0.0)


def _finish_panel(
    fig: Figure,
    panel_cfg: Mapping[str, Any],
    cmap_name: str,
    vlim: tuple[float, float],
    linespacing: float | None = None,
) -> None:
    tk: dict[str, Any] = dict(
        fontsize=ds.font_pt("title"), fontweight="bold", color=ds.INK, va="top"
    )
    if linespacing is not None:
        tk["linespacing"] = linespacing
    fig.text(
        float(panel_cfg["title_x"]), float(panel_cfg["title_y"]), str(panel_cfg["title"]), **tk
    )
    if (cbar_cfg := panel_cfg["colorbar"]) is None:
        return
    x0, y0, w, h = (float(v) for v in cbar_cfg["box"])
    vmin, vmax = vlim
    norm = (
        mcolors.TwoSlopeNorm(0.0, vmin, vmax)
        if vmin < 0.0 < vmax
        else mcolors.Normalize(vmin, vmax, clip=True)
    )
    legend_fs = ds.font_pt("legend")
    mappable = plt.cm.ScalarMappable(norm, ds.resolve_heatmap_cmap(cmap_name))
    cbar = fig.colorbar(mappable, cax=fig.add_axes((x0, y0, w, h)), orientation="horizontal")
    ticks = [vmin, 0.5 * (vmin + vmax), vmax]
    cbar.set_ticks(ticks, labels=[str(lbl) for lbl in cbar_cfg["tick_labels"]])
    cbar.ax.tick_params(labelsize=legend_fs, length=1.4, width=0.45, pad=1.0, colors=ds.INK)
    cbar.outline.set(linewidth=0.45, edgecolor=ds.INK_SEC)
    text_kw = {"fontsize": legend_fs, "va": "center"}
    lbl_x = float(cbar_cfg["label_box_x"])
    fig.text(lbl_x, y0 + 0.5 * h, str(cbar_cfg["label"]), color=ds.INK, **text_kw)
    if (swatch := cbar_cfg["swatch"]) is not None:
        swatch_ax, rect_w = ds.add_blank_axes(fig, swatch["box"]), float(swatch["rect_width"])
        rect = mpatches.Rectangle((0.01, 0.18), rect_w, 0.64, lw=0.45)
        swatch_ax.add_patch(rect).set(fc=str(swatch["facecolor"]), ec=ds.COL_LIGHT_GREY)
        swatch_ax.text(0.03 + rect_w, 0.5, str(swatch["label"]), color=ds.INK_SEC, **text_kw)


def prepare_heatmap_data(
    panel_cfg: Mapping[str, Any], tables: Mapping[str, Any]
) -> tuple[Any, list[dict[str, Any]]]:
    """Prepare heatmap arrays, masks, brackets, and audit rows from loaded attribution tables."""
    descriptors = tables["unit_cross_scope_chance"].query("analysis_mode == 'descriptor'")
    if str(panel_cfg["mode"]) == "lower_triangle":
        order = [str(gid) for gid in panel_cfg["group_order"]]
        piv = descriptors.pivot(index="unit_name", columns="group_id", values="highest_auc")
        matrix = piv.corr(method="spearman").loc[order, order].to_numpy(float)
        rows = [
            {"group_1": order[r], "group_2": order[c], "spearman_rho": float(matrix[r, c])}
            for r in range(1, len(order))
            for c in range(r)
        ]
        return matrix, rows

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
    values = subset[val_col].to_numpy(float).reshape(n_cols, n_rows).T
    row_labels = [str(catalog["plain_name"][code]) for code in all_codes]
    col_labels = [str(g["label"]) for g in groups]
    payload = (values, row_labels, col_labels, above_mask, col_mask, brackets, len(consistent))
    return payload, subset.to_dict("records")


def draw_heatmap_panel(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], tables: Mapping[str, Any]
) -> None:
    """Render a configured split-block or lower-triangle heatmap panel."""
    pos = subspec.get_position(fig)
    data, _ = prepare_heatmap_data(panel_cfg, tables)
    x0, y0, total_w, total_h = float(pos.x0), float(pos.y0), float(pos.width), float(pos.height)
    base_fs, tick_fs = ds.font_pt("base"), ds.font_pt("tick")
    is_split = str(panel_cfg["mode"]) == "split_block"
    if is_split:
        matrix, row_labels, col_labels, cell_mask, col_mask, brackets, split_row = data
        n_rows, n_cols = matrix.shape
        block_sizes = [int(size) for size in panel_cfg["block_sizes"]]
        vmin, vmax = (float(val) for val in panel_cfg["vlim"])
        cmap_name, below_cmap = str(panel_cfg["cmap"]), panel_cfg["below_cmap"]
        vlim = (vmin, vmax)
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
        if bool(panel_cfg["show_row_labels"]):
            first_ax = axes[0]
            first_ax.set_yticks(
                np.arange(n_rows), labels=row_labels, fontsize=base_fs, color=ds.INK
            )
            first_ax.tick_params(axis="y", length=0.0, pad=1.4)
            scale = block_sizes[0] * col_w * fig_w
            bx, lx = (-float(off) / scale for off in panel_cfg["bracket_offsets_mm"])
            y_tx = first_ax.get_yaxis_transform()
            ds.draw_bracket_labels(first_ax, brackets, bx, lx, transform=y_tx)
        hdr_colors = [
            ds.INK if (col_mask is None or col_mask[i]) else ds.COL_GREY for i in range(n_cols)
        ]
        if str(panel_cfg["header_style"]) == "tilted":
            hdr_y = y0 + total_h + 1.15 / fig_h
            tilt_kw = dict(fontsize=tick_fs, va="bottom", rotation=45.0, rotation_mode="anchor")
            for ci, label in enumerate(col_labels):
                for text, dx_mm in _TILTED_DUAL_HEADERS.get(label, ((label, 0.0),)):
                    hx = col_centers[ci] + float(dx_mm) / fig_w
                    fig.text(hx, hdr_y, text, color=hdr_colors[ci], **tilt_kw)
        else:
            col_offset = 0
            for ax, block_size in zip(axes, block_sizes, strict=True):
                ax.set(xticks=np.arange(block_size), xticklabels=[])
                ax.tick_params(
                    axis="x", length=1.6, width=0.45, color=ds.INK_SEC, top=True, bottom=False
                )
                x_tx = ax.get_xaxis_transform()
                for local_col in range(block_size):
                    ci = col_offset + local_col
                    ax.annotate(
                        col_labels[ci],
                        (local_col, 1.0),
                        xycoords=x_tx,
                        fontsize=tick_fs,
                        color=hdr_colors[ci],
                        **_HORIZ_HDR_KW,
                    )
                col_offset += block_size
    else:
        cmap_name, vlim = "rho_rose_navy", (-0.80, 0.80)
        vmin, vmax = vlim
        n_tri, norm = data.shape[0] - 1, mcolors.TwoSlopeNorm(0.0, vmin, vmax)
        lower = np.tril(data[1:, :-1])
        lower[np.triu_indices(n_tri, 1)] = np.nan
        ax = fig.add_axes((x0, y0, total_w, total_h), facecolor=ds.SURFACE)
        x_lbls, y_lbls = panel_cfg["x_labels"], panel_cfg["y_labels"]
        cmap = _draw_image(
            ax,
            lower,
            cmap_name,
            vmin,
            vmax,
            center=0.0,
            xtick_ha="center",
            x_labels=x_lbls,
            y_labels=y_lbls,
            xtick_rotation=0,
        )
        _draw_cell_grid(ax, n_tri, n_tri, ds.SURFACE, 0.70, 2.2)
        ax.plot([-0.5, 4.5], [3.5, 3.5], color=ds.COL_LIGHT_GREY, lw=0.7)
        cell_kw = {"fontsize": base_fs, "ha": "center", "va": "center", "zorder": 4.2}
        for r_idx, c_idx in zip(*np.where(np.isfinite(lower)), strict=True):
            val = float(lower[r_idx, c_idx])
            r_c, g_c, b_c = cmap(norm(float(np.clip(val, vmin, vmax))))[:3]
            color = ds.SURFACE if 0.299 * r_c + 0.587 * g_c + 0.114 * b_c < 0.48 else ds.INK
            txt = f"\u2212{abs(val):.2f}" if val < -0.005 else f"{abs(val):.2f}"
            ax.text(c_idx, r_idx, txt, color=color, **cell_kw)
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=base_fs, color=ds.INK, linespacing=0.82)
        ax.set_xticklabels(
            ax.get_xticklabels(), fontsize=tick_fs, color=ds.INK, va="top", linespacing=0.82
        )
        ax.tick_params(axis="both", length=1.6, width=0.50, pad=1.5, colors=ds.INK)
        ax.spines[["top", "right"]].set_visible(False)
        for name in ("left", "bottom"):
            ax.spines[name].set(linewidth=0.50, edgecolor=ds.INK_SEC)
    _finish_panel(fig, panel_cfg, cmap_name, vlim, linespacing=0.96 if is_split else None)
