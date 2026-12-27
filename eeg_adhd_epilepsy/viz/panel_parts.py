"""Shared matplotlib panel chrome: blank axes, brackets, titles, colorbars, and legends."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from eeg_adhd_epilepsy.viz import decoding_style as ds

__all__ = [
    "add_blank_axes",
    "draw_bottom_legend",
    "draw_bracket_labels",
    "draw_cloud_legend",
    "draw_panel_title",
    "draw_panel_title_and_colorbar",
]


def add_blank_axes(
    fig: Figure, box: Bbox | Sequence[float], ylim: tuple[float, float] = (0.0, 1.0)
) -> Axes:
    """Add a frameless axes at normalized figure ``box``."""
    ax = fig.add_axes(box)
    ax.set(xlim=(0.0, 1.0), ylim=ylim, xticks=[], yticks=[])
    ax.axis("off")
    return ax


def draw_bracket_labels(
    ax: Axes,
    brackets: Sequence[tuple[str, float, float, str]],
    line_x: float,
    text_x: float,
    transform: Any | None = None,
) -> None:
    """Draw vertical group brackets with bold right-aligned labels."""
    tx = ax.transData if transform is None else transform
    lkw = dict(color=ds.INK_SEC, lw=0.75, transform=tx, clip_on=False)
    tkw = dict(
        fontsize=ds.font_pt("base"),
        fontweight="bold",
        ha="right",
        va="center",
        transform=tx,
        linespacing=ds.LABEL_LINESPACING,
        clip_on=False,
    )
    for label, y0, y1, color in brackets:
        ax.plot([line_x, line_x], [y0 - 0.34, y1 + 0.34], **lkw)
        ax.text(text_x, 0.5 * (y0 + y1), label, color=color, **tkw)


def draw_panel_title(fig: Figure, x: float, y: float, title: str) -> None:
    """Draw a bold panel title with hanging indent under the first word when multi-line."""
    kw = dict(fontsize=ds.font_pt("title"), fontweight="bold", color=ds.INK, ha="left", va="top")
    if "\n" not in title:
        fig.text(x, y, title, **kw)
        return
    letter, body = title.split("   ", 1)
    fig_w_mm = fig.get_size_inches()[0] * ds.MM_PER_INCH
    fig.text(x, y, letter, **kw)
    fig.text(x + 4.1 / fig_w_mm, y, body, linespacing=ds.LABEL_LINESPACING, **kw)


def draw_panel_title_and_colorbar(
    fig: Figure, panel_cfg: Mapping[str, Any], cmap_name: str, vlim: tuple[float, float]
) -> None:
    """Draw a figure-level panel title and optional horizontal colourbar with swatch."""
    draw_panel_title(
        fig, float(panel_cfg["title_x"]), float(panel_cfg["title_y"]), str(panel_cfg["title"])
    )
    if "colorbar" not in panel_cfg:
        return
    cfg, (vmin, vmax) = panel_cfg["colorbar"], vlim
    x0, y0, width, height = (float(v) for v in cfg["box"])
    norm = (
        mcolors.TwoSlopeNorm(0.0, vmin, vmax)
        if vmin < 0.0 < vmax
        else mcolors.Normalize(vmin, vmax, clip=True)
    )
    fs = ds.font_pt("legend")
    mappable = plt.cm.ScalarMappable(norm, ds.resolve_heatmap_cmap(cmap_name))
    cbar = fig.colorbar(
        mappable, cax=fig.add_axes((x0, y0, width, height)), orientation="horizontal"
    )
    cbar.set_ticks(
        [vmin, 0.5 * (vmin + vmax), vmax], labels=[str(lbl) for lbl in cfg["tick_labels"]]
    )
    cbar.ax.tick_params(labelsize=fs, length=1.4, width=0.45, pad=1.0, colors=ds.INK)
    cbar.outline.set(linewidth=0.45, edgecolor=ds.INK_SEC)
    tkw = {"fontsize": fs, "va": "center"}
    fig.text(float(cfg["label_box_x"]), y0 + 0.5 * height, str(cfg["label"]), color=ds.INK, **tkw)
    if "swatch" in cfg:
        sw, rw = cfg["swatch"], float(cfg["swatch"]["rect_width"])
        ax = add_blank_axes(fig, tuple(map(float, sw["box"])))
        ax.add_patch(mpatches.Rectangle((0.01, 0.18), rw, 0.64, lw=0.45)).set(
            fc=str(sw["facecolor"]), ec=ds.COL_LIGHT_GREY
        )
        ax.text(0.03 + rw, 0.5, str(sw["label"]), color=ds.INK_SEC, **tkw)


def draw_bottom_legend(fig: Figure, legend_cfg: Mapping[str, Any], width_mm: float) -> float:
    """Draw a horizontal figure-wide dot legend from ``legend_cfg`` and return right edge (mm)."""
    y_fig, fs, title = (
        float(legend_cfg["y_fig"]),
        float(legend_cfg["fontsize"]),
        str(legend_cfg["title"]),
    )
    items = [(ds.resolve_color(str(it["color"])), str(it["label"])) for it in legend_cfg["items"]]
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0), frameon=False)
    ax.set(xlim=(0.0, width_mm), ylim=(0.0, 1.0), xticks=[], yticks=[])
    ax.patch.set_alpha(0.0)
    ax.set_zorder(10.0)
    ren, ppm = fig.canvas.get_renderer(), fig.dpi / ds.MM_PER_INCH
    tk: dict[str, Any] = dict(fontsize=fs, color=ds.INK, va="center", ha="left")
    ws_all = []
    for text, wt in ([(title, "bold")] if title else []) + [(lbl, "normal") for _, lbl in items]:
        a = ax.text(0.0, y_fig, text, fontweight=wt, **tk)
        ws_all.append(float(a.get_window_extent(ren).width) / ppm)
        a.remove()
    lw, ws = (ws_all[0], ws_all[1:]) if title else (0.0, ws_all)
    dd, dg, ig, ms = (
        float(legend_cfg[k])
        for k in ("dot_diameter_mm", "dot_gap_mm", "inter_gap_mm", "dot_markersize")
    )
    lg = float(legend_cfg["lead_gap_mm"]) if title else 0.0
    x = max(
        2.8,
        0.5 * (width_mm - (lw + lg + sum(dd + dg + w for w in ws) + ig * max(0, len(items) - 1))),
    )
    if title:
        ax.text(x, y_fig, title, fontweight="bold", **tk)
        x += lw + lg
    for (col, lbl), w in zip(items, ws, strict=True):
        ax.plot([x + 0.5 * dd], [y_fig], "o", ms=ms, mfc=col, mec="none")
        ax.text(x + dd + dg, y_fig, lbl, **tk)
        x += dd + dg + w + ig
    return x - ig


def draw_cloud_legend(fig: Figure, legend_cfg: Mapping[str, Any]) -> None:
    """Draw a two-part cloud legend box (summary items + multi-column colour grid)."""
    l_x, r_x, t_y, b_y = (float(v) for v in legend_cfg["box"])
    ax = add_blank_axes(fig, (l_x, b_y, r_x - l_x, t_y - b_y))
    leg_kw = dict(loc="upper left", frameon=False, fontsize=ds.font_pt("legend"), handlelength=1.15)
    leg_kw |= dict(handletextpad=0.45, borderpad=0.0, borderaxespad=0.0, labelcolor=ds.INK_SEC)
    h_top = []
    for item in legend_cfg["top_items"]:
        kind, col = str(item["kind"]), ds.resolve_color(str(item["color"]))
        mk: dict[str, Any] = (
            dict(ls="--", lw=0.80, color=col)
            if kind == "line"
            else dict(marker="o", ls="None", ms=3.6, mfc=ds.SURFACE, mec=col, mew=0.75)
            if kind == "ring"
            else dict(marker="o", ls="None", ms=3.4, mfc=col, mec="none")
        )
        h_top.append(mlines.Line2D([], [], label=str(item["label"]), **mk))
    top_kw = dict(
        bbox_to_anchor=(0.0, 1.0), ncol=1, labelspacing=float(legend_cfg["top_labelspacing"])
    )
    ax.add_artist(ax.legend(handles=h_top, **top_kw, **leg_kw))
    hkw = dict(fontsize=ds.font_pt("base"), fontweight="bold", color=ds.INK, ha="left", va="top")
    ax.text(
        0.0, float(legend_cfg["heading_y"]), str(legend_cfg["group_heading"]), clip_on=False, **hkw
    )
    items, ncol = list(legend_cfg["group_items"]), int(legend_cfg["group_ncol"])
    nrow = (len(items) + ncol - 1) // ncol
    ordered = [
        items[r * ncol + c] for c in range(ncol) for r in range(nrow) if r * ncol + c < len(items)
    ]
    dkw = dict(marker="o", ls="None", ms=3.5, mec="none")
    h_cols = [
        mlines.Line2D([], [], mfc=ds.resolve_color(str(i["color"])), label=str(i["label"]), **dkw)
        for i in ordered
    ]
    g_kw = dict(bbox_to_anchor=(0.0, float(legend_cfg["group_y"])), ncol=ncol)
    g_kw |= dict(
        labelspacing=float(legend_cfg["group_labelspacing"]),
        columnspacing=float(legend_cfg["group_columnspacing"]),
    )
    ax.legend(handles=h_cols, **g_kw, **leg_kw)
