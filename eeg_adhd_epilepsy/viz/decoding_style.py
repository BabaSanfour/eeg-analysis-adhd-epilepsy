"""Colours, typography, layout constants, and guessing curves for cohort decoding figures."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from eeg_adhd_epilepsy.analysis.decoding_summary import guessing_bounds_auc

__all__ = [
    "COL_ADHD_DIAG",
    "COL_BLOCK_DIVIDER",
    "COL_CHANCE_BAND",
    "COL_CHANCE_EDGE",
    "COL_CHANCE_LINE",
    "COL_CLOUD_INSIDE",
    "COL_CLOUD_OTHER",
    "COL_CLOUD_OUTSIDE_OTHER",
    "COL_COV",
    "COL_DIVIDER",
    "COL_GUESS_CURVE",
    "COL_NON_ADHD_DIAG",
    "COMORBIDITY_COHORT_PREFIX_TO_KEY",
    "COMORBIDITY_COLORS",
    "COMORBIDITY_LABELS",
    "COMORBIDITY_ROW_SPECS",
    "COMORBIDITY_SHORT_LABELS",
    "HEIGHT_204MM_IN",
    "INK",
    "INK_SEC",
    "MEDICATION_COLORS",
    "MEDICATION_LABELS",
    "PANEL_TITLE_PAD_PT",
    "PAPER_RC",
    "SURFACE",
    "THREE_EYE_SCOPES",
    "WIDTH_183MM_IN",
    "comorbidity_color_for_cohort",
    "comorbidity_key_for_cohort",
    "guessing_bounds_auc",
    "pub_style",
    "save_figure",
]

INK: Final[str] = "#0B0B0B"
INK_SEC: Final[str] = "#4F4E4B"
SURFACE: Final[str] = "#FFFFFF"

WIDTH_183MM_IN: Final[float] = 183.0 / 25.4
HEIGHT_204MM_IN: Final[float] = 204.0 / 25.4
PANEL_TITLE_PAD_PT: Final[float] = 4.5

PAPER_RC: Final[dict[str, object]] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 6.2,
    "axes.labelsize": 6.4,
    "axes.titlesize": 6.5,
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.titleweight": "normal",
    "axes.titlepad": 3.5,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 6.0,
    "legend.frameon": False,
    "axes.linewidth": 0.55,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.2,
    "hatch.linewidth": 0.50,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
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

COMORBIDITY_COLORS: Final[dict[str, str]] = {
    "all": "#0072B2",
    "no_autism": "#009E73",
    "with_epilepsy": "#D55E00",
    "no_epilepsy": "#CC79A7",
    "neither": "#C68600",
}

COMORBIDITY_LABELS: Final[dict[str, str]] = {
    "all": "All children",
    "no_autism": "Without autism",
    "with_epilepsy": "With epilepsy",
    "no_epilepsy": "Without epilepsy",
    "neither": "Neither epilepsy nor autism",
}

COMORBIDITY_SHORT_LABELS: Final[dict[str, str]] = {
    "all": "All children",
    "no_autism": "Without autism",
    "with_epilepsy": "With epilepsy",
    "no_epilepsy": "Without epilepsy",
    "neither": "Neither epilepsy\nnor autism",
}

COMORBIDITY_COHORT_PREFIX_TO_KEY: Final[dict[str, str]] = {
    "01_all_subjects": "all",
    "03_no_autism": "no_autism",
    "07_epilepsy_only": "with_epilepsy",
    "02_no_epilepsy": "no_epilepsy",
    "04_no_comorbidities": "neither",
}

MEDICATION_COLORS: Final[dict[str, str]] = {
    "methylphenidate": "#332288",
    "lisdexamfetamine": "#3B9AC6",
    "other_stimulant": "#882255",
}

MEDICATION_LABELS: Final[dict[str, str]] = {
    "methylphenidate": "Methylphenidate",
    "lisdexamfetamine": "Lisdexamfetamine",
    "other_stimulant": "Other stimulant",
    "none": "No medication",
}

COL_ADHD_DIAG: Final[str] = "#111827"
COL_NON_ADHD_DIAG: Final[str] = "#6B7280"
COL_COV: Final[str] = "#6B7280"
COL_CHANCE_BAND: Final[str] = "#D1D5DB"
COL_CHANCE_EDGE: Final[str] = "#9CA3AF"
COL_CHANCE_LINE: Final[str] = "#4B5563"
COL_DIVIDER: Final[str] = "#E5E7EB"
COL_BLOCK_DIVIDER: Final[str] = "#9CA3AF"
COL_CLOUD_OTHER: Final[str] = "#D1D5DB"
COL_CLOUD_INSIDE: Final[str] = "#C8CCD2"
COL_CLOUD_OUTSIDE_OTHER: Final[str] = "#8C9099"
COL_GUESS_CURVE: Final[str] = "#1F2937"

THREE_EYE_SCOPES: Final[tuple[tuple[str, str], ...]] = (
    ("EC_baseline", "Eyes closed"),
    ("EO_baseline", "Eyes open"),
    ("pooled", "Both eye states"),
)

COMORBIDITY_ROW_SPECS: Final[tuple[dict[str, Any], ...]] = (
    {
        "label": COMORBIDITY_SHORT_LABELS["all"],
        "full_label": COMORBIDITY_LABELS["all"],
        "cohort": "pooled_01_all_subjects_total",
        "target": "med_adhd_vs_ctrl",
        "color": COMORBIDITY_COLORS["all"],
        "group_key": "all",
    },
    {
        "label": COMORBIDITY_SHORT_LABELS["no_autism"],
        "full_label": COMORBIDITY_LABELS["no_autism"],
        "cohort": "pooled_03_no_autism_total",
        "target": "med_adhd_vs_ctrl",
        "color": COMORBIDITY_COLORS["no_autism"],
        "group_key": "no_autism",
    },
    {
        "label": COMORBIDITY_SHORT_LABELS["with_epilepsy"],
        "full_label": COMORBIDITY_LABELS["with_epilepsy"],
        "cohort": "pooled_07_epilepsy_only_total",
        "target": "med_adhd_vs_ctrl",
        "color": COMORBIDITY_COLORS["with_epilepsy"],
        "group_key": "with_epilepsy",
    },
    {
        "label": COMORBIDITY_SHORT_LABELS["no_epilepsy"],
        "full_label": COMORBIDITY_LABELS["no_epilepsy"],
        "cohort": "pooled_02_no_epilepsy_total",
        "target": "med_adhd_vs_ctrl",
        "color": COMORBIDITY_COLORS["no_epilepsy"],
        "group_key": "no_epilepsy",
    },
    {
        "label": COMORBIDITY_SHORT_LABELS["neither"],
        "full_label": COMORBIDITY_LABELS["neither"],
        "cohort": "pooled_04_no_comorbidities_total",
        "target": "med_adhd_vs_ctrl",
        "color": COMORBIDITY_COLORS["neither"],
        "group_key": "neither",
    },
)


def comorbidity_key_for_cohort(cohort: str) -> str:
    """Return comorbidity group key parsed from a cohort identifier."""
    text = str(cohort)
    for fragment, key in COMORBIDITY_COHORT_PREFIX_TO_KEY.items():
        if fragment in text:
            return key
    return "other_05_06"


def comorbidity_color_for_cohort(cohort: str, *, outside: bool = False) -> str:
    """Return the comorbidity colour for ``cohort``, or neutral grey for other subgroups."""
    key = comorbidity_key_for_cohort(cohort)
    if key in COMORBIDITY_COLORS:
        return COMORBIDITY_COLORS[key]
    return COL_CLOUD_OUTSIDE_OTHER if outside else COL_CLOUD_OTHER


@contextmanager
def pub_style() -> Iterator[None]:
    """Apply publication matplotlib styling temporarily."""
    with plt.rc_context(PAPER_RC):
        yield


def save_figure(
    fig: Figure,
    out_dir: Path,
    stem: str,
    *,
    dpi_png: int = 300,
) -> tuple[Path, Path]:
    """Save ``fig`` at its exact figure size as PDF and PNG, then close it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, dpi=400)
    fig.savefig(png_path, dpi=dpi_png)
    plt.close(fig)
    return pdf_path, png_path
