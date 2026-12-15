"""Colours, typography, and layout constants shared across decoding figures."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final

import matplotlib.pyplot as plt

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
    "GROUP_LABELS",
    "INK",
    "INK_SEC",
    "MEDICATION_COLORS",
    "MM_PER_INCH",
    "PANEL_TITLE_PAD_PT",
    "PAPER_RC",
    "SURFACE",
    "pub_style",
    "resolve_color",
    "short_label",
]

MM_PER_INCH: Final[float] = 25.4
PANEL_TITLE_PAD_PT: Final[float] = 4.5

INK: Final[str] = "#0B0B0B"
INK_SEC: Final[str] = "#4F4E4B"
SURFACE: Final[str] = "#FFFFFF"

COL_ADHD: Final[str] = "#111827"
COL_GUESS_CURVE: Final[str] = "#1F2937"
COL_CHARCOAL: Final[str] = "#374151"
COL_SLATE: Final[str] = "#4B5563"
COL_GREY: Final[str] = "#6B7280"
COL_MID_GREY: Final[str] = "#8C9099"
COL_LIGHT_GREY: Final[str] = "#9CA3AF"
COL_CLOUD_INSIDE: Final[str] = "#C8CCD2"
COL_PALE_SLATE: Final[str] = "#CBD5E1"
COL_PALE_GREY: Final[str] = "#D1D5DB"
COL_HIST_NEG: Final[str] = "#D5D8DD"
COL_DIVIDER: Final[str] = "#E5E7EB"

COMORBIDITY_COLORS: Final[dict[str, str]] = {
    "all": "#0072B2",
    "no_autism": "#009E73",
    "with_epilepsy": "#D55E00",
    "no_epilepsy": "#CC79A7",
    "neither": "#C68600",
}

MEDICATION_COLORS: Final[dict[str, str]] = {
    "methylphenidate": "#332288",
    "lisdexamfetamine": "#3B9AC6",
    "other_stimulant": "#882255",
    "none": "#999933",
    "mph_vs_ldx": "#CC6677",
    "med_vs_unmed": COL_ADHD,
}

GROUP_LABELS: Final[dict[str, str]] = {
    "all": "All children",
    "no_autism": "Without autism",
    "with_epilepsy": "With epilepsy",
    "no_epilepsy": "Without epilepsy",
    "neither": "Neither epilepsy nor autism",
    "methylphenidate": "Methylphenidate",
    "lisdexamfetamine": "Lisdexamfetamine",
    "other_stimulant": "Other stimulant",
    "none": "No medication",
    "mph_vs_ldx": "Methylphenidate vs lisdexamfetamine",
    "med_vs_unmed": "Medicated vs unmedicated",
}

_NAMED_COLORS: Final[dict[str, str]] = {
    **COMORBIDITY_COLORS,
    **MEDICATION_COLORS,
    "adhd": COL_ADHD,
    "non_adhd": COL_GREY,
    "comorbidity": COL_LIGHT_GREY,
    "covariates": COL_GREY,
    "slate": COL_SLATE,
}

PAPER_RC: Final[dict[str, object]] = {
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


def resolve_color(name_or_hex: str) -> str:
    """Resolve a named palette key to its hex colour, returning raw hex strings unchanged."""
    return _NAMED_COLORS.get(str(name_or_hex), str(name_or_hex))


def short_label(key: str) -> str:
    """Return a compact display label for ``key``, inserting a line break when needed."""
    label = GROUP_LABELS.get(key, key)
    return label.replace(" nor ", "\nnor ") if len(label) > 20 and " nor " in label else label


@contextmanager
def pub_style() -> Iterator[None]:
    """Apply publication matplotlib styling temporarily."""
    with plt.rc_context(PAPER_RC):
        yield
