"""Monochrome analysis workflow schematic panel."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import matplotlib.patches as mpatches
import numpy as np
from matplotlib.axes import Axes
from matplotlib.path import Path as MplPath

from eeg_adhd_epilepsy.viz.decoding_style import INK, PANEL_TITLE_PAD_PT, SURFACE

__all__ = ["draw_workflow_panel"]

_COL_ARROW = "#374151"
_COL_BODY = "#374151"
_COL_MUTED = "#6B7280"
_COL_FILL_TRAIN = "#D1D5DB"
_COL_BASELINE = "#CBD5E1"


def _draw_arrow(
    ax: Axes, p0: tuple[float, float], p1: tuple[float, float], scale: float = 6.0
) -> None:
    ax.annotate(
        "",
        xy=p1,
        xytext=p0,
        arrowprops={
            "arrowstyle": "-|>,head_length=0.36,head_width=0.22",
            "mutation_scale": scale,
            "color": _COL_ARROW,
            "lw": 0.74,
            "shrinkA": 0.0,
            "shrinkB": 0.0,
        },
        zorder=3.6,
    )


def _draw_ortho_path(ax: Axes, pts: list[tuple[float, float]], radius: float = 1.0) -> None:
    verts: list[tuple[float, float]] = [pts[0]]
    codes: list[int] = [MplPath.MOVETO]
    for i in range(1, len(pts) - 1):
        p_prev, p_cur, p_next = pts[i - 1], pts[i], pts[i + 1]
        v1 = np.array([p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]], dtype=float)
        v2 = np.array([p_next[0] - p_cur[0], p_next[1] - p_cur[1]], dtype=float)
        l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        r = min(radius, 0.45 * l1, 0.45 * l2)
        verts.extend(
            [
                (p_cur[0] - r * v1[0] / l1, p_cur[1] - r * v1[1] / l1),
                p_cur,
                (p_cur[0] + r * v2[0] / l2, p_cur[1] + r * v2[1] / l2),
            ]
        )
        codes.extend([MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3])
    verts.append(pts[-1])
    codes.append(MplPath.LINETO)
    ax.add_patch(
        mpatches.PathPatch(
            MplPath(verts, codes),
            facecolor="none",
            edgecolor=_COL_ARROW,
            lw=0.74,
            capstyle="round",
            zorder=3.4,
        )
    )


def _draw_icons(ax: Axes, n_folds: int) -> None:
    t = np.linspace(0.0, 1.0, 160)
    x = (12.2 - 6.75) + t * 13.5
    ax.plot(
        x,
        49.43 + 0.97 * (0.72 * np.sin(10 * np.pi * t + 0.2) + 0.28 * np.sin(20 * np.pi * t)),
        color=INK,
        lw=0.78,
        solid_capstyle="round",
        zorder=3,
    )
    ax.plot(
        x,
        47.06
        + 0.70
        * (
            0.48 * np.sin(15 * np.pi * t + 1.0)
            + 0.36 * np.sin(26 * np.pi * t + 0.4)
            + 0.16 * np.cos(6 * np.pi * t)
        ),
        color=_COL_MUTED,
        lw=0.72,
        solid_capstyle="round",
        zorder=3,
    )

    n_train = n_folds - 1
    bw = (19.6 - (n_folds - 1) * 0.65) / n_folds
    x0, y0 = 16.2 - 9.8, 14.3 - 1.55
    for idx in range(n_folds):
        is_test = idx >= n_train
        ax.add_patch(
            mpatches.Rectangle(
                (x0 + idx * (bw + 0.65), y0),
                bw,
                3.1,
                facecolor=SURFACE if is_test else _COL_FILL_TRAIN,
                edgecolor=_COL_ARROW,
                lw=0.70,
                linestyle=(0, (2.2, 1.4)) if is_test else "-",
                zorder=3.0,
            )
        )
    ax.text(
        x0 + (n_train * bw + (n_train - 1) * 0.65) / 2.0,
        y0 - 2.1,
        "train",
        fontsize=6.0,
        color=_COL_MUTED,
        ha="center",
        va="center",
    )
    ax.text(
        x0 + n_train * (bw + 0.65) + bw / 2.0,
        y0 - 2.1,
        "test",
        fontsize=6.0,
        color=INK,
        fontweight="bold",
        ha="center",
        va="center",
    )

    px0, py0 = 48.4 - 9.4, 13.8 - 2.7
    ax.plot([px0, px0 + 18.8], [py0, py0], color=_COL_BASELINE, lw=0.55, zorder=2.2)
    xs = np.linspace(px0 + 0.9, px0 + 17.9, 13)
    rel_h = np.array([0.16, 0.44, 0.25, 0.56, 0.34, 0.68, 0.22, 0.92, 0.48, 0.30, 0.60, 0.24, 0.40])
    ys, peak_i = py0 + rel_h * 5.4, int(np.argmax(rel_h))
    mask = np.arange(len(xs)) != peak_i
    ax.scatter(
        xs[mask], ys[mask], s=10.5, facecolor=SURFACE, edgecolor=_COL_MUTED, lw=0.72, zorder=3.2
    )
    ax.scatter([xs[peak_i]], [ys[peak_i]], s=17.0, facecolor=INK, edgecolor=INK, lw=0.6, zorder=4.2)
    _draw_arrow(
        ax, (xs[peak_i] - 4.4, ys[peak_i] + 0.8), (xs[peak_i] - 0.9, ys[peak_i] + 0.1), scale=5.5
    )

    cx0, cy0 = 80.5 - 9.4, 13.8 - 2.75
    z = np.linspace(-2.9, 2.9, 120)
    pdf = np.exp(-0.5 * z * z)
    bx, by = cx0 + (z + 2.9) / 7.45 * 18.8, cy0 + (pdf / pdf.max()) * 4.95
    x_p95 = cx0 + (1.645 + 2.9) / 7.45 * 18.8
    ax.fill_between(
        bx[bx <= x_p95], cy0, by[bx <= x_p95], color=_COL_FILL_TRAIN, alpha=0.55, zorder=2.4
    )
    ax.plot(bx, by, color=_COL_MUTED, lw=0.82, zorder=3.0)
    ax.plot([cx0, cx0 + 18.8], [cy0, cy0], color=_COL_ARROW, lw=0.62, zorder=3.1)
    ax.plot(
        [x_p95, x_p95],
        [cy0, cy0 + 5.28],
        color=_COL_ARROW,
        lw=0.82,
        linestyle=(0, (2.1, 1.3)),
        zorder=3.6,
    )
    ax.scatter([cx0 + 0.91 * 18.8], [cy0 + 0.44], s=14.0, color=INK, zorder=4.3)


def draw_workflow_panel(ax: Axes, summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Draw the monochrome analysis workflow schematic onto ``ax``."""
    ax.set(xlim=(0.0, 95.0), ylim=(0.0, 56.0))
    ax.axis("off")
    ax.set_title(
        "b   Analysis",
        loc="left",
        fontsize=7.2,
        fontweight="bold",
        color=INK,
        pad=PANEL_TITLE_PAD_PT,
    )
    _draw_icons(ax, int(summary["n_cv_folds"]))

    headers = [
        (12.2, 54.0, "Resting EEG"),
        (45.2, 54.0, "Descriptors"),
        (81.2, 54.0, f"{summary['n_analyses_total']:,} analyses"),
        (16.2, 19.6, "Unseen children"),
        (48.4, 19.6, "Best analysis"),
        (80.5, 19.6, "Chance"),
    ]
    for x, y, text in headers:
        ax.text(x, y, text, fontsize=6.4, fontweight="bold", color=INK, ha="center", va="center")

    bodies = [
        (12.2, 42.4, "eyes closed, eyes open"),
        (12.2, 38.8, f"{summary['n_electrodes']} electrodes"),
        (45.2, 49.4, f"{summary['n_feature_types']} types"),
        (45.2, 45.4, f"{summary['n_window_features']:,} ({summary['window_seconds']}-s windows)"),
        (45.2, 41.4, f"{summary['n_recording_features']:,} (summarised over windows)"),
        (81.2, 48.8, f"{summary['n_analysis_kinds']} kinds of analysis"),
        (81.2, 44.2, f"{summary['n_models']} models"),
        (16.2, 7.2, f"{summary['n_cv_folds']}-fold, grouped by child or pair"),
        (16.2, 4.2, "scored by a model"),
        (16.2, 1.4, "that never saw it"),
        (48.4, 6.6, "highest AUC in each group"),
        (80.5, 6.6, "same search on"),
        (80.5, 3.2, f"{summary['n_shuffles']:,} shuffled diagnoses"),
    ]
    for x, y, text in bodies:
        ax.text(x, y, text, fontsize=6.0, color=_COL_BODY, ha="center", va="center")

    for p0, p1 in (
        ((23.0, 47.4), (27.6, 47.4)),
        ((61.6, 47.4), (65.8, 47.4)),
        ((29.2, 13.8), (34.4, 13.8)),
        ((61.2, 13.8), (66.4, 13.8)),
        ((16.2, 23.0), (16.2, 21.6)),
    ):
        _draw_arrow(ax, p0, p1)
    for x_br in (16.2, 41.0):
        _draw_arrow(ax, (x_br, 30.8), (x_br, 28.6), scale=5.5)

    _draw_ortho_path(ax, [(81.2, 38.0), (81.2, 34.4), (16.2, 34.4), (16.2, 22.5)])
    _draw_ortho_path(ax, [(41.0, 34.4), (41.0, 24.4), (16.2, 24.4)])
    ax.scatter([41.0, 16.2], [34.4, 24.4], s=4.8, color=_COL_ARROW, zorder=4.2)
    ax.text(
        18.0,
        29.8,
        "Not matched",
        fontsize=6.2,
        fontweight="bold",
        color=INK,
        ha="left",
        va="center",
    )
    ax.text(
        42.8,
        31.2,
        "Matched pairs",
        fontsize=6.2,
        fontweight="bold",
        color=INK,
        ha="left",
        va="center",
    )
    ax.text(
        42.8,
        27.4,
        "sex, age, epilepsy, drug-resistant epilepsy, autism",
        fontsize=6.0,
        color=_COL_MUTED,
        ha="left",
        va="center",
    )

    src = str(summary["source_file"])
    return [
        {"panel": "b", "metric": key, "value": summary[key], "source_file": src}
        for key in (
            "n_eye_states",
            "n_electrodes",
            "window_seconds",
            "n_feature_types",
            "n_subfamilies",
            "n_window_features",
            "n_recording_features",
            "n_analyses_total",
            "n_target_analyses",
            "n_analysis_kinds",
            "n_models",
            "n_cv_folds",
            "n_shuffles",
        )
    ]
