"""19-channel MNE scalp topomap grids for electrode-level attribution figures."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import Any

import mne
import numpy as np
from coco_pipe.viz import info_from_montage
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec

from eeg_adhd_epilepsy.viz import decoding_style as ds

_LEGACY_1020_MAP = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
_MAP_DIAM_MM = 16.4
_RING_STYLE = {"marker": "o", "ls": "None", "mfc": "none", "clip_on": False}
_STAR_STYLE = {"marker": "*", "ls": "None", "ms": 5.2, "mfc": ds.SURFACE, "mec": ds.INK, "mew": 0.6}
_TOPO_KWARGS = {"contours": 0, "sphere": (0.0, 0.0, 0.0, 0.098), "extrapolate": "head", "size": 1.5}


@lru_cache(maxsize=1)
def _mne_info_19() -> Any:
    channels = [_LEGACY_1020_MAP.get(ch, ch) for ch in ds.CHANNELS_19]
    return info_from_montage(channels, montage="easycap-M1", sfreq=200.0)


def prepare_topomap_items(
    panel_cfg: Mapping[str, Any], tables: Mapping[str, Any]
) -> tuple[list[tuple[Any, ...]], list[dict[str, Any]]]:
    """Prepare scalp-map item tuples and audit rows from loaded attribution tables."""
    channels, source, groups = ds.CHANNELS_19, str(panel_cfg["source"]), list(panel_cfg["groups"])
    is_sfs, by_scope = source == "sfs10_electrode_freq", source == "unit_by_scope_chance"
    scopes = [str(scope) for scope in panel_cfg["scopes"]] if by_scope else [None]
    if is_sfs:
        keys = [(str(g["group_id"]), ch) for g in groups for ch in channels]
        freq = tables[source].set_index(["group_id", "unit_name"])["fold_presence_pct"]
        subset = freq.reindex(keys, fill_value=0.0).reset_index()
        above_index = tables["flat_sfs10_chance"].set_index(["cohort", "target"])["above_chance"]
    else:
        idx_cols = ["cohort", "target", *(["scope"] if by_scope else []), "unit_name"]
        sensor_idx = tables[source].query("analysis_mode == 'sensor'").set_index(idx_cols)
        keys = [
            (str(g["cohort"]), str(g["target"]), *([sc] if by_scope else []), ch)
            for sc in scopes
            for g in groups
            for ch in channels
        ]
        subset = sensor_idx.reindex(keys).reset_index()

    items, n_channels, block_idx = [], len(channels), 0
    val_col = "fold_presence_pct" if is_sfs else "highest_auc"
    for _ in scopes:
        for group in groups:
            chunk = subset.iloc[block_idx * n_channels : (block_idx + 1) * n_channels]
            block_idx += 1
            values = chunk[val_col].to_numpy(float)
            sig_mask = None if is_sfs else chunk["above_chance"].eq(True).to_numpy(bool)
            above = bool(above_index.loc[(group["cohort"], group["target"])]) if is_sfs else None
            map_label = str(group.get("map_label", group["label"]))
            items.append((map_label, values, sig_mask, int(np.argmax(values)), above))
    return items, subset.to_dict("records")


def draw_topomap_panel(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], tables: Mapping[str, Any]
) -> None:
    """Render a 2x4 or 2x8 grid of 19-channel scalp maps with colorbar and optional key."""
    pos = subspec.get_position(fig)
    items, _ = prepare_topomap_items(panel_cfg, tables)
    fig_w, fig_h = fig.get_size_inches() * ds.MM_PER_INCH
    n_cols, col_gap = int(panel_cfg["n_cols"]), float(panel_cfg["col_gap_mm"])
    divider_after, row_labels = panel_cfg["divider_after"], panel_cfg["row_labels"]
    has_div, div_gap = int(divider_after is not None), (4.9 if divider_after is not None else 0.0)
    lbl_w = 17.7 if row_labels is not None else 0.0
    total_w = n_cols * _MAP_DIAM_MM + max(0, n_cols - 1 - has_div) * col_gap + has_div * div_gap
    x0 = pos.x0 * fig_w + lbl_w + max(0.0, (pos.width * fig_w - lbl_w - total_w) * 0.5)
    top_mm, extra = (1.0 - pos.y1) * fig_h, div_gap - col_gap
    col_xs = [
        x0 + c * (_MAP_DIAM_MM + col_gap) + (extra if has_div and c > int(divider_after) else 0.0)
        for c in range(n_cols)
    ]
    top_pad, row_gap = float(panel_cfg["top_pad_mm"]), float(panel_cfg["row_gap_mm"])
    row_ys = [top_mm + top_pad + r * (_MAP_DIAM_MM + row_gap) for r in range(2)]
    base_fs = ds.font_pt("base")
    if row_labels is not None:
        row_kw = dict(fontsize=base_fs, fontweight="bold", color=ds.INK, ha="right", va="center")
        for row_idx, text in enumerate(row_labels):
            row_y = 1.0 - (row_ys[row_idx] + 0.5 * _MAP_DIAM_MM) / fig_h
            fig.text((x0 - 1.7) / fig_w, row_y, str(text), **row_kw)
    if has_div:
        div_x = (col_xs[int(divider_after)] + _MAP_DIAM_MM + 0.5 * div_gap) / fig_w
        div_top, div_bot = row_ys[0] - 7.0, row_ys[-1] + _MAP_DIAM_MM + 3.4
        div_box = (div_x - 0.001, 1.0 - div_bot / fig_h, 0.002, (div_bot - div_top) / fig_h)
        ds.add_blank_axes(fig, div_box).plot(
            [0.5, 0.5], [0.0, 1.0], color=ds.COL_LIGHT_GREY, lw=0.70
        )

    vlim = (float(panel_cfg["vlim"][0]), float(panel_cfg["vlim"][1]))
    main_cmap, below_cmap = str(panel_cfg["cmap"]), panel_cfg["below_cmap"]
    value_fmt, top_only = str(panel_cfg["value_fmt"]), row_labels is not None
    channels, mne_info, diam = ds.CHANNELS_19, _mne_info_19(), _MAP_DIAM_MM
    txt_base = dict(fontsize=base_fs, ha="center")

    for idx, (label, values, sig_mask, best_idx, above) in enumerate(items):
        row_idx, col_idx = divmod(idx, n_cols)
        is_split = below_cmap is not None and above is not None
        cmap_key = (main_cmap if above else str(below_cmap)) if is_split else main_cmap
        box = (
            col_xs[col_idx] / fig_w,
            1.0 - (row_ys[row_idx] + diam) / fig_h,
            diam / fig_w,
            diam / fig_h,
        )
        map_ax = fig.add_axes(box, fc=ds.SURFACE)
        cmap = ds.resolve_heatmap_cmap(cmap_key)
        mne.viz.plot_topomap(
            values, mne_info, axes=map_ax, show=False, cmap=cmap, vlim=vlim, **_TOPO_KWARGS
        )
        for line in map_ax.lines:
            if line.get_linestyle() != "None" and line.get_marker() != "o":
                line.set_linewidth(0.50)
        scatter = next(c for c in map_ax.collections if isinstance(c, PathCollection))
        scatter.set(sizes=[1.05**2], linewidths=0.25)
        coords = np.asarray(scatter.get_offsets(), dtype=float)
        if sig_mask is not None and np.any(sig_mask):
            px, py = coords[sig_mask, 0], coords[sig_mask, 1]
            for ms, mec, mew, zo in ((3.9, ds.SURFACE, 1.25, 7.5), (3.3, ds.INK, 0.72, 8.0)):
                map_ax.plot(px, py, ms=ms, mec=mec, mew=mew, zorder=zo, **_RING_STYLE)
        bx, by = coords[best_idx]
        map_ax.plot(bx, by, zorder=9.0, clip_on=False, **_STAR_STYLE)

        center_x = (col_xs[col_idx] + 0.5 * diam) / fig_w
        if not top_only or row_idx == 0:
            header_bold = above if is_split else True
            header_y = 1.0 - (row_ys[row_idx] - 0.55) / fig_h
            fig.text(
                center_x,
                header_y,
                label,
                va="bottom",
                fontweight="bold" if header_bold else "normal",
                color=ds.INK if header_bold else ds.COL_GREY,
                linespacing=ds.LABEL_LINESPACING,
                **txt_base,
            )
        footer_bold = above if is_split else bool(sig_mask[best_idx])
        footer_y = 1.0 - (row_ys[row_idx] + diam + 0.55) / fig_h
        footer_text = f"{channels[best_idx]} ({value_fmt.format(values[best_idx])})"
        fig.text(
            center_x,
            footer_y,
            footer_text,
            va="top",
            fontweight="bold" if footer_bold else "normal",
            color=ds.INK if footer_bold else ds.COL_GREY,
            **txt_base,
        )

    ds.draw_panel_title_and_colorbar(fig, panel_cfg, main_cmap, vlim)
    if (key_cfg := panel_cfg["key"]) is not None:
        key_ax = ds.add_blank_axes(fig, key_cfg["box"])
        second_x, legend_fs = float(key_cfg["second_x"]), ds.font_pt("legend")
        key_ax.plot(0.025, 0.5, ms=4.2, mec=ds.INK, mew=0.80, **_RING_STYLE)
        key_ax.plot(0.025, 0.5, marker="o", ms=1.2, mfc=ds.INK, mec=ds.INK, ls="None")
        key_ax.text(0.062, 0.5, "Above chance (95%)", fontsize=legend_fs, color=ds.INK, va="center")
        key_ax.plot(second_x, 0.5, clip_on=False, **{**_STAR_STYLE, "ms": 6.0})
        key_ax.text(
            second_x + 0.04, 0.5, "Highest electrode", fontsize=legend_fs, color=ds.INK, va="center"
        )
