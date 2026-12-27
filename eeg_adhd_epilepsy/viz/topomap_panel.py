"""19-channel MNE scalp topomap grids for electrode-level attribution figures."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import Any

import mne
import numpy as np
import pandas as pd
from coco_pipe.viz import info_from_montage
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec

from eeg_adhd_epilepsy.utils.constants import BASIC_1020_CHANNELS
from eeg_adhd_epilepsy.viz import decoding_style as ds
from eeg_adhd_epilepsy.viz import panel_parts as pp


@lru_cache(maxsize=1)
def _mne_info_19() -> Any:
    legacy = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
    return info_from_montage(
        [legacy[ch] if ch in legacy else ch for ch in BASIC_1020_CHANNELS],
        montage="easycap-M1",
        sfreq=200.0,
    )


def draw_topomap_panel(
    fig: Figure, subspec: SubplotSpec, panel_cfg: Mapping[str, Any], panel_df: pd.DataFrame
) -> None:
    """Render a 2x4 or 2x8 grid of 19-channel scalp maps from precomputed ``panel_df``."""
    pos, channels = subspec.get_position(fig), BASIC_1020_CHANNELS
    n_ch, groups = len(channels), list(panel_cfg["groups"])
    fig_w, fig_h = fig.get_size_inches() * ds.MM_PER_INCH
    diam = 16.4
    ring_kw = dict(marker="o", ls="None", mfc="none", clip_on=False)
    star_kw = dict(marker="*", ls="None", ms=5.2, mfc=ds.SURFACE, mec=ds.INK, mew=0.6)
    topo_kw = dict(contours=0, sphere=(0.0, 0.0, 0.0, 0.098), extrapolate="head", size=1.5)
    n_cols, col_gap = int(panel_cfg["n_cols"]), float(panel_cfg["col_gap_mm"])
    has_div, has_row_labels = "divider_after" in panel_cfg, "row_labels" in panel_cfg
    div_gap, lbl_w = (4.9 if has_div else 0.0), (17.7 if has_row_labels else 0.0)
    total_w = n_cols * diam + max(0, n_cols - 1 - int(has_div)) * col_gap + int(has_div) * div_gap
    x0 = pos.x0 * fig_w + lbl_w + max(0.0, (pos.width * fig_w - lbl_w - total_w) * 0.5)
    top_mm, extra = (1.0 - pos.y1) * fig_h, div_gap - col_gap
    col_xs = [
        x0
        + c * (diam + col_gap)
        + (extra if has_div and c > int(panel_cfg["divider_after"]) else 0.0)
        for c in range(n_cols)
    ]
    row_ys = [
        top_mm + float(panel_cfg["top_pad_mm"]) + r * (diam + float(panel_cfg["row_gap_mm"]))
        for r in range(2)
    ]
    base_fs = ds.font_pt("base")
    if has_row_labels:
        rkw = dict(fontsize=base_fs, fontweight="bold", color=ds.INK, ha="right", va="center")
        for r_i, text in enumerate(panel_cfg["row_labels"]):
            fig.text((x0 - 1.7) / fig_w, 1.0 - (row_ys[r_i] + 0.5 * diam) / fig_h, str(text), **rkw)
    if has_div:
        div_x = (col_xs[int(panel_cfg["divider_after"])] + diam + 0.5 * div_gap) / fig_w
        div_top, div_bot = row_ys[0] - 7.0, row_ys[-1] + diam + 3.4
        div_box = (div_x - 0.001, 1.0 - div_bot / fig_h, 0.002, (div_bot - div_top) / fig_h)
        pp.add_blank_axes(fig, div_box).plot(
            [0.5, 0.5], [0.0, 1.0], color=ds.COL_LIGHT_GREY, lw=0.70
        )

    vlim = (float(panel_cfg["vlim"][0]), float(panel_cfg["vlim"][1]))
    main_cmap, is_split = str(panel_cfg["cmap"]), "below_cmap" in panel_cfg
    val_col, hi_col = str(panel_cfg["value_col"]), str(panel_cfg["highest_col"])
    value_fmt, mne_info = str(panel_cfg["value_fmt"]), _mne_info_19()
    txt_base = dict(fontsize=base_fs, ha="center")

    for idx in range(len(panel_df) // n_ch):
        chunk = panel_df.iloc[idx * n_ch : (idx + 1) * n_ch]
        values = chunk[val_col].to_numpy(float)
        best_idx = int(chunk.loc[chunk[hi_col].astype(bool), "channel_order"].iloc[0])
        group = groups[idx % len(groups)]
        label = str(group["map_label"]) if "map_label" in group else str(group["label"])
        row_idx, col_idx = divmod(idx, n_cols)
        if is_split:
            above = bool(chunk["sfs10_above_chance"].iloc[0])
            cmap_key, sig_mask = (main_cmap if above else str(panel_cfg["below_cmap"])), None
            header_bold = footer_bold = above
        else:
            cmap_key, sig_mask = main_cmap, chunk["above_chance"].eq(True).to_numpy(bool)
            header_bold, footer_bold = True, bool(sig_mask[best_idx])
        box = (
            col_xs[col_idx] / fig_w,
            1.0 - (row_ys[row_idx] + diam) / fig_h,
            diam / fig_w,
            diam / fig_h,
        )
        map_ax = fig.add_axes(box, fc=ds.SURFACE)
        cmap = ds.resolve_heatmap_cmap(cmap_key)
        mne.viz.plot_topomap(
            values, mne_info, axes=map_ax, show=False, cmap=cmap, vlim=vlim, **topo_kw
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
                map_ax.plot(px, py, ms=ms, mec=mec, mew=mew, zorder=zo, **ring_kw)
        map_ax.plot(*coords[best_idx], zorder=9.0, clip_on=False, **star_kw)

        cx = (col_xs[col_idx] + 0.5 * diam) / fig_w
        if not has_row_labels or row_idx == 0:
            fig.text(
                cx,
                1.0 - (row_ys[row_idx] - 0.55) / fig_h,
                label,
                va="bottom",
                fontweight="bold" if header_bold else "normal",
                color=ds.INK if header_bold else ds.COL_GREY,
                linespacing=ds.LABEL_LINESPACING,
                **txt_base,
            )
        fig.text(
            cx,
            1.0 - (row_ys[row_idx] + diam + 0.55) / fig_h,
            f"{channels[best_idx]} ({value_fmt.format(values[best_idx])})",
            va="top",
            fontweight="bold" if footer_bold else "normal",
            color=ds.INK if footer_bold else ds.COL_GREY,
            **txt_base,
        )

    pp.draw_panel_title_and_colorbar(fig, panel_cfg, main_cmap, vlim)
    if "key" in panel_cfg:
        key_cfg = panel_cfg["key"]
        key_ax = pp.add_blank_axes(fig, tuple(map(float, key_cfg["box"])))
        sx, lkw = (
            float(key_cfg["second_x"]),
            dict(fontsize=ds.font_pt("legend"), color=ds.INK, va="center"),
        )
        key_ax.plot(0.025, 0.5, ms=4.2, mec=ds.INK, mew=0.80, **ring_kw)
        key_ax.plot(0.025, 0.5, marker="o", ms=1.2, mfc=ds.INK, mec=ds.INK, ls="None")
        key_ax.text(0.062, 0.5, str(key_cfg["above_chance_label"]), **lkw)
        key_ax.plot(sx, 0.5, clip_on=False, **{**star_kw, "ms": 6.0})
        key_ax.text(sx + 0.04, 0.5, str(key_cfg["highest_label"]), **lkw)
