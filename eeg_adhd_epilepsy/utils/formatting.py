"""Shared formatting helpers for reports and summaries."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd


def reorder_columns_front(df: pd.DataFrame, front: Sequence[str]) -> pd.DataFrame:
    """Return *df* with *front* columns first, remaining columns in order.

    Front columns that are absent from *df* are skipped, so callers can pass a
    canonical front-ordering without first checking which columns exist.
    """
    front_present = [column for column in front if column in df.columns]
    rest = [column for column in df.columns if column not in front_present]
    return df[front_present + rest]


def format_duration_hms(seconds: float | None) -> str:
    try:
        value = max(0.0, float(seconds))
    except (TypeError, ValueError):
        return "0s"
    if not math.isfinite(value):
        return "0s"
    hours, value = divmod(value, 3600)
    minutes, value = divmod(value, 60)
    sec_component = f"{f'{value:.2f}'.rstrip('0').rstrip('.') or '0'}s"
    if hours >= 1:
        return f"{int(hours)}h {int(minutes)}m {sec_component}"
    if minutes >= 1:
        return f"{int(minutes)}m {sec_component}"
    return sec_component


def format_clock_time(value: object) -> str:
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(timestamp):
        return ""
    return timestamp.strftime("%H:%M:%S")


_TEX_ESC_TBL = str.maketrans(
    {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_"}
)


def tex_escape(text: object) -> str:
    """Escape plain text for LaTeX table cells."""
    return (
        str(text)
        .translate(_TEX_ESC_TBL)
        .replace("\u2013", "--")
        .replace("\u2014", "---")
        .replace("\u2212", "$-$")
        .replace(" Hz", "~Hz")
    )


def format_interval(
    median: float,
    lo: float,
    hi: float,
    *,
    decimals: int = 3,
    signed: bool = False,
) -> str:
    """Format a central value and 95% interval for LaTeX table cells."""
    m, lo_v, hi_v = float(median), float(lo), float(hi)
    if not signed:
        return f"{m:.{decimals}f} [{lo_v:.{decimals}f}--{hi_v:.{decimals}f}]"

    def _signed(v: float) -> str:
        if v < 0:
            return f"$-${abs(v):.{decimals}f}"
        if v > 0:
            return f"+{v:.{decimals}f}"
        return f"{0.0:.{decimals}f}"

    return f"{_signed(m)} [{_signed(lo_v)} to {_signed(hi_v)}]"


def format_signed_diff(value: float, *, minus: str = "\u2212") -> str:
    """Format a signed three-decimal difference, clamping near-zero to ``0.000``."""
    if abs(value) < 5e-4:
        return "0.000"
    return f"{minus}{abs(value):.3f}" if value < 0 else f"+{value:.3f}"
