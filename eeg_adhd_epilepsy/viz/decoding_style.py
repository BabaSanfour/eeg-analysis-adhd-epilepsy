"""Colours, typography, and colormaps shared across decoding figures."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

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
    "font_pt",
    "pub_style",
    "resolve_color",
    "resolve_font_sizes",
    "resolve_heatmap_cmap",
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
_CMAPS: dict[str, tuple[Any, ...]] = {
    "auc_purple": ("Purples", 0.22, 0.86),
    "below_greys": ("Greys", 0.06, 0.62),
    "pick_teal": ((0, 0.25, 0.55, 0.82, 1), "#F2FAF9 #BFE3DF #54ABA2 #156F68 #073E3A".split()),
    "rho_rose_navy": ((0, 0.25, 0.5, 0.75, 1), "#9B3344 #DFAAB2 #F7F7F7 #6B8EAD #1A3A5C".split()),
}


def resolve_color(name_or_hex: str) -> str:
    """Resolve a named palette key to its hex colour, leaving explicit ``#`` hex unchanged."""
    val = str(name_or_hex)
    return val if val.startswith("#") else str(_NAMED_COLORS[val])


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
