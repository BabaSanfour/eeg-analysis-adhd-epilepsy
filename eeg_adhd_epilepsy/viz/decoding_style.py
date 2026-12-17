"""Colours, typography, and layout constants shared across decoding figures."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

__all__ = [
    "COL_ADHD",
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
]

MM_PER_INCH, PANEL_TITLE_PAD_PT = 25.4, 4.5
INK, INK_SEC, SURFACE = "#0B0B0B", "#4F4E4B", "#FFFFFF"
COL_ADHD, COL_GUESS_CURVE, COL_CHARCOAL = "#111827", "#1F2937", "#374151"
COL_SLATE, COL_GREY, COL_MID_GREY = "#4B5563", "#6B7280", "#8C9099"
COL_LIGHT_GREY, COL_CLOUD_INSIDE, COL_PALE_SLATE = "#9CA3AF", "#C8CCD2", "#CBD5E1"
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
    "cloud_other": COL_MID_GREY,
    "between_curves": "#B8BDC5",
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
    """Resolve a named palette key to its hex colour, returning raw hex strings unchanged."""
    return _NAMED_COLORS.get(str(name_or_hex), str(name_or_hex))


def resolve_font_sizes(figure_cfg: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Resolve typography role sizes (pt) from optional figure configuration."""
    sizes = dict(DEFAULT_FONTS)
    if not figure_cfg:
        return sizes
    scale = float(figure_cfg.get("font_scale", 1.0))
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
    return _ACTIVE_FONTS.get(role, _ACTIVE_FONTS["base"])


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
    y_fig = float(legend_cfg.get("y_fig", 0.011))
    fontsize = float(legend_cfg.get("fontsize", font_pt("legend")))
    title = str(legend_cfg.get("title", ""))
    items = [(resolve_color(str(it["color"])), str(it["label"])) for it in legend_cfg["items"]]

    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0), frameon=False)
    ax.set(xlim=(0.0, width_mm), ylim=(0.0, 1.0), xticks=[], yticks=[])
    ax.patch.set_alpha(0.0)
    ax.set_zorder(10.0)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_per_mm = fig.dpi / MM_PER_INCH

    def _text_w_mm(text: str, weight: str = "normal") -> float:
        artist = ax.text(
            0.0, y_fig, text, fontsize=fontsize, fontweight=weight, va="center", ha="left"
        )
        bbox = artist.get_window_extent(renderer)
        artist.remove()
        return float(bbox.width) / px_per_mm

    lead_w = _text_w_mm(title, "bold") if title else 0.0
    item_ws = [_text_w_mm(lbl) for _, lbl in items]
    dot_d = float(legend_cfg.get("dot_diameter_mm", 1.15))
    dot_gap = float(legend_cfg.get("dot_gap_mm", 0.65))
    lead_gap = float(legend_cfg.get("lead_gap_mm", 1.50)) if title else 0.0
    inter_gap = float(legend_cfg.get("inter_gap_mm", 1.70))
    dot_ms = float(legend_cfg.get("dot_markersize", 3.7))
    total_w = (
        lead_w
        + lead_gap
        + sum(dot_d + dot_gap + w for w in item_ws)
        + inter_gap * max(0, len(items) - 1)
    )
    x_cur = max(2.8, 0.5 * (width_mm - total_w))

    if title:
        ax.text(
            x_cur,
            y_fig,
            title,
            fontsize=fontsize,
            fontweight="bold",
            color=INK,
            va="center",
            ha="left",
        )
        x_cur += lead_w + lead_gap

    for (col, lbl), w_mm in zip(items, item_ws, strict=True):
        ax.plot(
            [x_cur + 0.5 * dot_d],
            [y_fig],
            marker="o",
            markersize=dot_ms,
            markerfacecolor=col,
            markeredgecolor="none",
            linestyle="None",
        )
        x_cur += dot_d + dot_gap
        ax.text(
            x_cur,
            y_fig,
            lbl,
            fontsize=fontsize,
            fontweight="normal",
            color=INK,
            va="center",
            ha="left",
        )
        x_cur += w_mm + inter_gap

    return x_cur - inter_gap
