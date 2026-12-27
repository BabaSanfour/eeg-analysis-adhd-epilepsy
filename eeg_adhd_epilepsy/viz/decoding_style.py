"""Colours, typography, and layout constants shared across decoding figures."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec

__all__ = [
    "CHANNELS_19",
    "COL_ADHD",
    "COL_AUC_PURPLE",
    "COL_BETWEEN_CURVES",
    "COL_CHANCE_CURVE",
    "COL_CHARCOAL",
    "COL_CLOUD_INSIDE",
    "COL_DIVIDER",
    "COL_GREY",
    "COL_HIST_NEG",
    "COL_LIGHT_GREY",
    "COL_MID_GREY",
    "COL_PALE_GREY",
    "COL_PALE_SLATE",
    "COL_SLATE",
    "COMORBIDITY_COLORS",
    "DEFAULT_FONTS",
    "INK",
    "INK_SEC",
    "LABEL_LINESPACING",
    "MEDICATION_COLORS",
    "MM_PER_INCH",
    "PANEL_TITLE_PAD_PT",
    "PAPER_RC",
    "SURFACE",
    "add_blank_axes",
    "draw_bracket_labels",
    "draw_panel_title",
    "draw_panel_title_and_colorbar",
    "font_pt",
    "pub_style",
    "resolve_color",
    "resolve_font_sizes",
    "resolve_heatmap_cmap",
    "draw_bottom_legend",
    "draw_cloud_legend",
]

MM_PER_INCH, PANEL_TITLE_PAD_PT, LABEL_LINESPACING = 25.4, 4.5, 1.0
INK, INK_SEC, SURFACE = "#0B0B0B", "#4F4E4B", "#FFFFFF"
COL_ADHD, COL_CHANCE_CURVE, COL_CHARCOAL = "#111827", "#1F2937", "#374151"
COL_SLATE, COL_GREY, COL_MID_GREY = "#4B5563", "#6B7280", "#8C9099"
COL_LIGHT_GREY, COL_CLOUD_INSIDE, COL_BETWEEN_CURVES = "#9CA3AF", "#C8CCD2", "#B8BDC5"
COL_PALE_SLATE = "#CBD5E1"
COL_PALE_GREY, COL_HIST_NEG, COL_DIVIDER = "#D1D5DB", "#D5D8DD", "#E5E7EB"
COL_AUC_PURPLE = "#61409b"
CHANNELS_19 = tuple("Fp1 Fp2 F7 F3 Fz F4 F8 T3 C3 Cz C4 T4 T5 P3 Pz P4 T6 O1 O2".split())

COMORBIDITY_COLORS = {
    "all": "#0072B2",
    "no_autism": "#009E73",
    "with_epilepsy": "#D55E00",
    "no_epilepsy": "#CC79A7",
    "neither": "#C68600",
}
MEDICATION_COLORS = {
    "methylphenidate": "#332288",
    "lisdexamfetamine": "#3B9AC6",
    "other_stimulant": "#882255",
    "none": "#999933",
    "mph_vs_ldx": "#CC6677",
    "med_vs_unmed": COL_ADHD,
}
_NAMED_COLORS = {
    **COMORBIDITY_COLORS,
    **MEDICATION_COLORS,
    "girls": "#A23B2A",
    "boys": "#1B6B7C",
    "age_5_8": "#7E57C2",
    "age_9_12": "#2D6A4F",
    "age_13_18": "#B06D3B",
    "adhd": COL_ADHD,
    "non_adhd": COL_GREY,
    "comorbidity": COL_LIGHT_GREY,
    "covariates": COL_GREY,
    "slate": COL_SLATE,
    "mid_grey": COL_MID_GREY,
    "cloud_inside": COL_CLOUD_INSIDE,
    "cloud_other": COL_MID_GREY,
    "chance_curve": COL_CHANCE_CURVE,
    "ink": INK,
    "between_curves": COL_BETWEEN_CURVES,
}
PAPER_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 6.0,
    "axes.labelsize": 6.2,
    "axes.titlesize": 7.2,
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.titleweight": "bold",
    "axes.titlepad": PANEL_TITLE_PAD_PT,
    "axes.edgecolor": INK_SEC,
    "axes.linewidth": 0.55,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 6.0,
    "legend.frameon": False,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.2,
    "hatch.linewidth": 0.50,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.unicode_minus": True,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "savefig.transparent": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


DEFAULT_FONTS: dict[str, float] = {
    "base": 6.0,
    "tick": 6.0,
    "legend": 6.0,
    "label": 6.2,
    "value": 6.3,
    "subhead": 6.6,
    "title": 7.2,
}
_ACTIVE_FONTS: dict[str, float] = dict(DEFAULT_FONTS)


def resolve_color(name_or_hex: str) -> str:
    """Resolve a named palette key to its hex colour, leaving explicit ``#`` hex unchanged."""
    val = str(name_or_hex)
    return val if val.startswith("#") else str(_NAMED_COLORS[val])


_CMAPS: dict[str, tuple[Any, ...]] = {
    "auc_purple": ("Purples", 0.22, 0.86),
    "below_greys": ("Greys", 0.06, 0.62),
    "pick_teal": ((0, 0.25, 0.55, 0.82, 1), "#F2FAF9 #BFE3DF #54ABA2 #156F68 #073E3A".split()),
    "rho_rose_navy": ((0, 0.25, 0.5, 0.75, 1), "#9B3344 #DFAAB2 #F7F7F7 #6B8EAD #1A3A5C".split()),
}


def add_blank_axes(
    fig: Figure, spec_or_box: SubplotSpec | Sequence[float], ylim: tuple[float, float] = (0.0, 1.0)
) -> Axes:
    """Add a frameless axes from a ``SubplotSpec`` or normalized figure ``box``."""
    is_spec = isinstance(spec_or_box, SubplotSpec)
    ax = fig.add_subplot(spec_or_box) if is_spec else fig.add_axes(tuple(map(float, spec_or_box)))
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
    line_kw = dict(color=INK_SEC, lw=0.75, transform=tx, clip_on=False)
    txt_kw = dict(
        fontsize=font_pt("base"),
        fontweight="bold",
        ha="right",
        va="center",
        transform=tx,
        linespacing=LABEL_LINESPACING,
        clip_on=False,
    )
    for label, y0, y1, color in brackets:
        ax.plot([line_x, line_x], [y0 - 0.34, y1 + 0.34], **line_kw)
        ax.text(text_x, 0.5 * (y0 + y1), label, color=color, **txt_kw)


def draw_panel_title(fig: Figure, x: float, y: float, title: str) -> None:
    """Draw a bold panel title with hanging indent under the first word when multi-line."""
    kw = dict(fontsize=font_pt("title"), fontweight="bold", color=INK, ha="left", va="top")
    if "\n" not in title:
        fig.text(x, y, title, **kw)
        return
    letter, body = title.split("   ", 1)
    fig_w_mm = fig.get_size_inches()[0] * MM_PER_INCH
    fig.text(x, y, letter, **kw)
    fig.text(x + 4.1 / fig_w_mm, y, body, linespacing=LABEL_LINESPACING, **kw)


def draw_panel_title_and_colorbar(
    fig: Figure,
    panel_cfg: Mapping[str, Any],
    cmap_name: str,
    vlim: tuple[float, float],
) -> None:
    """Draw a figure-level panel title and optional horizontal colourbar with swatch."""
    draw_panel_title(
        fig, float(panel_cfg["title_x"]), float(panel_cfg["title_y"]), str(panel_cfg["title"])
    )
    if (cbar_cfg := panel_cfg["colorbar"]) is None:
        return
    x0, y0, width, height = (float(val) for val in cbar_cfg["box"])
    vmin, vmax = vlim
    norm = (
        mcolors.TwoSlopeNorm(0.0, vmin, vmax)
        if vmin < 0.0 < vmax
        else mcolors.Normalize(vmin, vmax, clip=True)
    )
    legend_fs = font_pt("legend")
    mappable = plt.cm.ScalarMappable(norm, resolve_heatmap_cmap(cmap_name))
    cbar = fig.colorbar(
        mappable, cax=fig.add_axes((x0, y0, width, height)), orientation="horizontal"
    )
    ticks = [vmin, 0.5 * (vmin + vmax), vmax]
    cbar.set_ticks(ticks, labels=[str(lbl) for lbl in cbar_cfg["tick_labels"]])
    cbar.ax.tick_params(labelsize=legend_fs, length=1.4, width=0.45, pad=1.0, colors=INK)
    cbar.outline.set(linewidth=0.45, edgecolor=INK_SEC)
    text_kw = {"fontsize": legend_fs, "va": "center"}
    lbl_x = float(cbar_cfg["label_box_x"])
    fig.text(lbl_x, y0 + 0.5 * height, str(cbar_cfg["label"]), color=INK, **text_kw)
    if (swatch := cbar_cfg["swatch"]) is not None:
        swatch_ax, rect_w = add_blank_axes(fig, swatch["box"]), float(swatch["rect_width"])
        rect = mpatches.Rectangle((0.01, 0.18), rect_w, 0.64, lw=0.45)
        swatch_ax.add_patch(rect).set(fc=str(swatch["facecolor"]), ec=COL_LIGHT_GREY)
        swatch_ax.text(0.03 + rect_w, 0.5, str(swatch["label"]), color=INK_SEC, **text_kw)


def resolve_heatmap_cmap(name: str) -> mcolors.Colormap:
    """Resolve a named attribution colormap."""
    spec = _CMAPS[name]
    colors = (
        plt.get_cmap(spec[0])(np.linspace(spec[1], spec[2], 256))
        if len(spec) == 3
        else list(zip(*spec, strict=True))
    )
    return mcolors.LinearSegmentedColormap.from_list(name, colors)


def resolve_font_sizes(figure_cfg: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Resolve typography role sizes (pt) from optional figure configuration."""
    sizes = dict(DEFAULT_FONTS)
    if not figure_cfg:
        return sizes
    fonts = figure_cfg["fonts"]
    if "base" in fonts:
        base = float(fonts["base"])
        sizes.update(base=base, tick=base, legend=base)
    sizes.update({str(k): float(v) for k, v in fonts.items() if v is not None})
    if (floor := figure_cfg["min_font_pt"]) is not None:
        sizes = {k: max(v, float(floor)) for k, v in sizes.items()}
    return sizes


def font_pt(role: str = "base") -> float:
    """Return the active font size in points for ``role``."""
    return float(_ACTIVE_FONTS[role])


@contextmanager
def pub_style(figure_cfg: Mapping[str, Any] | None = None) -> Iterator[None]:
    """Apply publication matplotlib styling temporarily, honouring config font sizes."""
    sizes = resolve_font_sizes(figure_cfg)
    rc = {
        **PAPER_RC,
        "font.size": sizes["base"],
        "axes.labelsize": sizes["label"],
        "axes.titlesize": sizes["title"],
        "xtick.labelsize": sizes["tick"],
        "ytick.labelsize": sizes["tick"],
        "legend.fontsize": sizes["legend"],
    }
    prev = dict(_ACTIVE_FONTS)
    _ACTIVE_FONTS.clear()
    _ACTIVE_FONTS.update(sizes)
    try:
        with plt.rc_context(rc):
            yield
    finally:
        _ACTIVE_FONTS.clear()
        _ACTIVE_FONTS.update(prev)


def draw_bottom_legend(fig: Figure, legend_cfg: Mapping[str, Any], width_mm: float) -> float:
    """Draw a horizontal figure-wide dot legend from ``legend_cfg`` and return right edge (mm)."""
    y_fig, fs, title = (
        float(legend_cfg["y_fig"]),
        float(legend_cfg["fontsize"]),
        str(legend_cfg["title"]),
    )
    items = [(resolve_color(str(it["color"])), str(it["label"])) for it in legend_cfg["items"]]
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0), frameon=False)
    ax.set(xlim=(0.0, width_mm), ylim=(0.0, 1.0), xticks=[], yticks=[])
    ax.patch.set_alpha(0.0)
    ax.set_zorder(10.0)
    ren, ppm = fig.canvas.get_renderer(), fig.dpi / MM_PER_INCH
    tk: dict[str, Any] = dict(fontsize=fs, color=INK, va="center", ha="left")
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
    total_w = lw + lg + sum(dd + dg + w for w in ws) + ig * max(0, len(items) - 1)
    x = max(2.8, 0.5 * (width_mm - total_w))
    if title:
        ax.text(x, y_fig, title, fontweight="bold", **tk)
        x += lw + lg
    for (col, lbl), w in zip(items, ws, strict=True):
        ax.plot([x + 0.5 * dd], [y_fig], "o", ms=ms, mfc=col, mec="none")
        ax.text(x + dd + dg, y_fig, lbl, **tk)
        x += dd + dg + w + ig
    return x - ig


def _legend_handle(kind: str, color: str, label: str, ms: float = 3.4) -> mlines.Line2D:
    if kind == "line":
        return mlines.Line2D([], [], ls="--", lw=0.80, color=color, label=label)
    if kind == "ring":
        return mlines.Line2D(
            [], [], marker="o", ls="None", ms=3.6, mfc=SURFACE, mec=color, mew=0.75, label=label
        )
    return mlines.Line2D([], [], marker="o", ls="None", ms=ms, mfc=color, mec="none", label=label)


def draw_cloud_legend(fig: Figure, legend_cfg: Mapping[str, Any]) -> None:
    """Draw a two-part cloud legend box (summary items + multi-column colour grid)."""
    l_x, r_x, t_y, b_y = (float(v) for v in legend_cfg["box"])
    ax = add_blank_axes(fig, (l_x, b_y, r_x - l_x, t_y - b_y))
    leg_kw = dict(loc="upper left", frameon=False, fontsize=font_pt("legend"), handlelength=1.15)
    leg_kw |= dict(handletextpad=0.45, borderpad=0.0, borderaxespad=0.0, labelcolor=INK_SEC)
    h_top = [
        _legend_handle(str(i["kind"]), resolve_color(str(i["color"])), str(i["label"]))
        for i in legend_cfg["top_items"]
    ]
    l1 = ax.legend(
        handles=h_top,
        bbox_to_anchor=(0.0, 1.0),
        ncol=1,
        labelspacing=float(legend_cfg["top_labelspacing"]),
        **leg_kw,
    )
    ax.add_artist(l1)
    hkw = dict(
        fontsize=font_pt("base"), fontweight="bold", color=INK, ha="left", va="top", clip_on=False
    )
    ax.text(0.0, float(legend_cfg["heading_y"]), str(legend_cfg["group_heading"]), **hkw)
    items, ncol = list(legend_cfg["group_items"]), int(legend_cfg["group_ncol"])
    nrow = (len(items) + ncol - 1) // ncol
    ordered = [
        items[r * ncol + c] for c in range(ncol) for r in range(nrow) if r * ncol + c < len(items)
    ]
    h_cols = [
        _legend_handle("dot", resolve_color(str(i["color"])), str(i["label"]), ms=3.5)
        for i in ordered
    ]
    g_kw = dict(
        bbox_to_anchor=(0.0, float(legend_cfg["group_y"])),
        ncol=ncol,
        labelspacing=float(legend_cfg["group_labelspacing"]),
        columnspacing=float(legend_cfg["group_columnspacing"]),
    )
    ax.legend(handles=h_cols, **g_kw, **leg_kw)
