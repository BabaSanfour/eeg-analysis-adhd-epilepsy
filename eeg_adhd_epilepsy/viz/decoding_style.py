"""Colours, typography, and layout constants shared across decoding figures."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

__all__ = [
    "COL_ADHD",
    "COL_BETWEEN_CURVES",
    "COL_CHARCOAL",
    "COL_CLOUD_INSIDE",
    "COL_DIVIDER",
    "COL_GREY",
    "COL_GUESS_CURVE",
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
    "MEDICATION_COLORS",
    "MM_PER_INCH",
    "PANEL_TITLE_PAD_PT",
    "PAPER_RC",
    "SURFACE",
    "font_pt",
    "pub_style",
    "resolve_color",
    "resolve_font_sizes",
    "draw_bottom_legend",
    "draw_cloud_legend",
]

MM_PER_INCH, PANEL_TITLE_PAD_PT = 25.4, 4.5
INK, INK_SEC, SURFACE = "#0B0B0B", "#4F4E4B", "#FFFFFF"
COL_ADHD, COL_GUESS_CURVE, COL_CHARCOAL = "#111827", "#1F2937", "#374151"
COL_SLATE, COL_GREY, COL_MID_GREY = "#4B5563", "#6B7280", "#8C9099"
COL_LIGHT_GREY, COL_CLOUD_INSIDE, COL_BETWEEN_CURVES = "#9CA3AF", "#C8CCD2", "#B8BDC5"
COL_PALE_SLATE = "#CBD5E1"
COL_PALE_GREY, COL_HIST_NEG, COL_DIVIDER = "#D1D5DB", "#D5D8DD", "#E5E7EB"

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
    "adhd": COL_ADHD,
    "non_adhd": COL_GREY,
    "comorbidity": COL_LIGHT_GREY,
    "covariates": COL_GREY,
    "slate": COL_SLATE,
    "mid_grey": COL_MID_GREY,
    "cloud_inside": COL_CLOUD_INSIDE,
    "cloud_other": COL_MID_GREY,
    "guess_curve": COL_GUESS_CURVE,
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


def resolve_font_sizes(figure_cfg: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Resolve typography role sizes (pt) from optional figure configuration."""
    sizes = dict(DEFAULT_FONTS)
    if not figure_cfg:
        return sizes
    raw_scale = figure_cfg.get("font_scale")
    scale = 1.0 if raw_scale is None else float(raw_scale)
    if "base_font_pt" in figure_cfg and figure_cfg["base_font_pt"] is not None:
        scale *= float(figure_cfg["base_font_pt"]) / DEFAULT_FONTS["base"]
    if scale != 1.0:
        sizes = {k: round(v * scale, 4) for k, v in sizes.items()}
    fonts_cfg = figure_cfg.get("fonts")
    if isinstance(fonts_cfg, Mapping):
        if "base" in fonts_cfg:
            base_val = float(fonts_cfg["base"])
            sizes["base"] = base_val
            if "tick" not in fonts_cfg:
                sizes["tick"] = base_val
            if "legend" not in fonts_cfg:
                sizes["legend"] = base_val
        for role, val in fonts_cfg.items():
            if val is not None:
                sizes[str(role)] = float(val)
    if "min_font_pt" in figure_cfg and figure_cfg["min_font_pt"] is not None:
        floor = float(figure_cfg["min_font_pt"])
        sizes = {k: max(v, floor) for k, v in sizes.items()}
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
    y_fig, fs = float(legend_cfg["y_fig"]), float(legend_cfg["fontsize"])
    title = str(legend_cfg.get("title") or "")
    items = [(resolve_color(str(it["color"])), str(it["label"])) for it in legend_cfg["items"]]
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0), frameon=False)
    ax.set(xlim=(0.0, width_mm), ylim=(0.0, 1.0), xticks=[], yticks=[])
    ax.patch.set_alpha(0.0)
    ax.set_zorder(10.0)
    ren, ppm = fig.canvas.get_renderer(), fig.dpi / MM_PER_INCH
    tk: dict[str, Any] = {"fontsize": fs, "color": INK, "va": "center", "ha": "left"}
    ws_all = []
    for text, wt in ([(title, "bold")] if title else []) + [(lbl, "normal") for _, lbl in items]:
        a = ax.text(0.0, y_fig, text, fontweight=wt, **tk)
        ws_all.append(float(a.get_window_extent(ren).width) / ppm)
        a.remove()
    lw, ws = (ws_all[0], ws_all[1:]) if title else (0.0, ws_all)
    dd, dg = float(legend_cfg["dot_diameter_mm"]), float(legend_cfg["dot_gap_mm"])
    lg = float(legend_cfg["lead_gap_mm"]) if title else 0.0
    ig, ms = float(legend_cfg["inter_gap_mm"]), float(legend_cfg["dot_markersize"])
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


def draw_cloud_legend(fig: Figure, legend_cfg: Mapping[str, Any]) -> None:
    """Draw a two-part cloud legend box (summary items + optional multi-column colour grid)."""
    l_x, r_x, t_y, b_y = (float(v) for v in legend_cfg["box"])
    ax = fig.add_axes((l_x, b_y, r_x - l_x, t_y - b_y), frameon=False)
    ax.axis("off")
    ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.0), xticks=[], yticks=[])
    h_top = []
    for it in legend_cfg["top_items"]:
        col, lbl, kind = resolve_color(str(it["color"])), str(it["label"]), str(it["kind"])
        if kind == "line":
            h_top.append(mlines.Line2D([], [], ls="--", lw=0.80, color=col, label=lbl))
        elif kind == "ring":
            h_top.append(
                mlines.Line2D(
                    [], [], marker="o", ls="None", ms=3.6, mfc=SURFACE, mec=col, mew=0.75, label=lbl
                )
            )
        else:
            h_top.append(
                mlines.Line2D([], [], marker="o", ls="None", ms=3.4, mfc=col, mec="none", label=lbl)
            )
    leg_kw: dict[str, Any] = {
        "loc": "upper left",
        "frameon": False,
        "fontsize": font_pt("legend"),
        "handlelength": 1.15,
        "handletextpad": 0.45,
        "borderpad": 0.0,
        "borderaxespad": 0.0,
        "labelcolor": INK_SEC,
    }
    l1 = ax.legend(
        handles=h_top,
        bbox_to_anchor=(0.0, 1.0),
        ncol=1,
        labelspacing=float(legend_cfg.get("top_labelspacing", 0.22)),
        **leg_kw,
    )
    ax.add_artist(l1)
    head_y = float(legend_cfg.get("heading_y", 0.50))
    ax.text(
        0.0,
        head_y,
        str(legend_cfg["group_heading"]),
        fontsize=font_pt("base"),
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
        clip_on=False,
    )
    items = list(legend_cfg["group_items"])
    ncol = int(legend_cfg.get("group_ncol", 1))
    nrow = (len(items) + ncol - 1) // ncol
    ordered = [
        items[r * ncol + c] for c in range(ncol) for r in range(nrow) if r * ncol + c < len(items)
    ]
    h_cols = [
        mlines.Line2D(
            [],
            [],
            marker="o",
            ls="None",
            ms=3.5,
            mfc=resolve_color(str(it["color"])),
            mec="none",
            label=str(it["label"]),
        )
        for it in ordered
    ]
    ax.legend(
        handles=h_cols,
        bbox_to_anchor=(0.0, float(legend_cfg.get("group_y", head_y - 0.14))),
        ncol=ncol,
        labelspacing=float(legend_cfg.get("group_labelspacing", 0.22)),
        columnspacing=float(legend_cfg.get("group_columnspacing", 1.10)),
        **leg_kw,
    )
