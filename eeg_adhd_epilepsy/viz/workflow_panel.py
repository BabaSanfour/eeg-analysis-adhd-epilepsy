"""Monochrome analysis workflow schematic panel."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import matplotlib.patches as mpatches
import numpy as np
from matplotlib.axes import Axes
from matplotlib.path import Path as MplPath

from eeg_adhd_epilepsy.utils.artifacts import require_key
from eeg_adhd_epilepsy.viz.decoding_style import (
    COL_CHARCOAL,
    COL_GREY,
    COL_PALE_GREY,
    COL_PALE_SLATE,
    INK,
    SURFACE,
    font_pt,
)

__all__ = ["draw_workflow_panel"]

_CENTER: dict[str, Any] = {"ha": "center", "va": "center"}
_LEFT: dict[str, Any] = {"ha": "left", "va": "center"}


def _arrow(ax: Axes, p0: tuple[float, float], p1: tuple[float, float], scale: float = 6.0) -> None:
    props = {
        "arrowstyle": "-|>,head_length=0.36,head_width=0.22",
        "mutation_scale": scale,
        "color": COL_CHARCOAL,
        "lw": 0.74,
        "shrinkA": 0.0,
        "shrinkB": 0.0,
    }
    ax.annotate("", xy=p1, xytext=p0, arrowprops=props, zorder=3.6)


def _ortho(ax: Axes, pts: list[tuple[float, float]], radius: float = 1.0) -> None:
    verts, codes = [pts[0]], [MplPath.MOVETO]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        u_in, u_out = np.subtract(p1, p0, dtype=float), np.subtract(p2, p1, dtype=float)
        li, lo = float(np.linalg.norm(u_in)), float(np.linalg.norm(u_out))
        r = min(radius, 0.45 * li, 0.45 * lo)
        verts.extend(
            [
                (p1[0] - r * u_in[0] / li, p1[1] - r * u_in[1] / li),
                p1,
                (p1[0] + r * u_out[0] / lo, p1[1] + r * u_out[1] / lo),
            ]
        )
        codes.extend([MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3])
    verts.append(pts[-1])
    codes.append(MplPath.LINETO)
    patch = mpatches.PathPatch(
        MplPath(verts, codes), fc="none", ec=COL_CHARCOAL, lw=0.74, capstyle="round", zorder=3.4
    )
    ax.add_patch(patch)


def _draw_wave_and_folds(ax: Axes, n_folds: int, *, compact: bool = False) -> None:
    t = np.linspace(0.0, 1.0, 160)
    x = 5.45 + t * 13.5
    if compact:
        w1_y, w1_a, w2_y, w2_a = 48.2, 0.78, 46.2, 0.58
        y0, bh, lbl_dy = 14.6, 2.6, 2.1
    else:
        w1_y, w1_a, w2_y, w2_a = 49.43, 0.97, 47.06, 0.70
        y0, bh, lbl_dy = 12.75, 3.1, 2.1
    w1 = w1_y + w1_a * (0.72 * np.sin(10 * np.pi * t + 0.2) + 0.28 * np.sin(20 * np.pi * t))
    w2 = w2_y + w2_a * (
        0.48 * np.sin(15 * np.pi * t + 1.0)
        + 0.36 * np.sin(26 * np.pi * t + 0.4)
        + 0.16 * np.cos(6 * np.pi * t)
    )
    ax.plot(x, w1, color=INK, lw=0.78, solid_capstyle="round", zorder=3)
    ax.plot(x, w2, color=COL_GREY, lw=0.72, solid_capstyle="round", zorder=3)

    n_tr, bw, x0 = n_folds - 1, (19.6 - (n_folds - 1) * 0.65) / n_folds, 6.4
    for idx in range(n_folds):
        is_te = idx >= n_tr
        fc, ls = (SURFACE, (0, (2.2, 1.4))) if is_te else (COL_PALE_GREY, "-")
        rect = mpatches.Rectangle(
            (x0 + idx * (bw + 0.65), y0),
            bw,
            bh,
            fc=fc,
            ec=COL_CHARCOAL,
            lw=0.70,
            ls=ls,
            zorder=3.0,
        )
        ax.add_patch(rect)
    ax.text(
        x0 + (n_tr * bw + (n_tr - 1) * 0.65) / 2.0,
        y0 - lbl_dy,
        "train",
        color=COL_GREY,
        **_CENTER,
    )
    ax.text(
        x0 + n_tr * (bw + 0.65) + bw / 2.0,
        y0 - lbl_dy,
        "test",
        color=INK,
        fontweight="bold",
        **_CENTER,
    )


def _draw_peak_and_null(ax: Axes, *, compact: bool = False) -> None:
    px0, py0, ph = (39.0, 12.2, 4.7) if compact else (39.0, 11.1, 5.4)
    ax.plot([px0, px0 + 18.8], [py0, py0], color=COL_PALE_SLATE, lw=0.55, zorder=2.2)
    xs = np.linspace(px0 + 0.9, px0 + 17.9, 13)
    rel = np.array([0.16, 0.44, 0.25, 0.56, 0.34, 0.68, 0.22, 0.92, 0.48, 0.30, 0.60, 0.24, 0.40])
    ys, pk = py0 + rel * ph, int(np.argmax(rel))
    m = np.arange(len(xs)) != pk
    ax.scatter(xs[m], ys[m], s=10.5, fc=SURFACE, ec=COL_GREY, lw=0.72, zorder=3.2)
    ax.scatter([xs[pk]], [ys[pk]], s=17.0, fc=INK, ec=INK, lw=0.6, zorder=4.2)
    _arrow(ax, (xs[pk] - 4.4, ys[pk] + 0.7), (xs[pk] - 0.9, ys[pk] + 0.1), scale=5.5)

    cx0, cy0, ch, p95_h = (71.1, 12.2, 4.4, 4.7) if compact else (71.1, 11.05, 4.95, 5.28)
    z = np.linspace(-2.9, 2.9, 120)
    pdf = np.exp(-0.5 * z * z)
    bx, by = cx0 + (z + 2.9) / 7.45 * 18.8, cy0 + (pdf / pdf.max()) * ch
    x_p95 = cx0 + (1.645 + 2.9) / 7.45 * 18.8
    ax.fill_between(
        bx[bx <= x_p95], cy0, by[bx <= x_p95], color=COL_PALE_GREY, alpha=0.55, zorder=2.4
    )
    ax.plot(bx, by, color=COL_GREY, lw=0.82, zorder=3.0)
    ax.plot([cx0, cx0 + 18.8], [cy0, cy0], color=COL_CHARCOAL, lw=0.62, zorder=3.1)
    ax.plot(
        [x_p95, x_p95],
        [cy0, cy0 + p95_h],
        color=COL_CHARCOAL,
        lw=0.82,
        ls=(0, (2.1, 1.3)),
        zorder=3.6,
    )
    ax.scatter([cx0 + 0.91 * 18.8], [cy0 + 0.42], s=14.0, color=INK, zorder=4.3)


def _body_items(
    s: Mapping[str, Any], *, wrap: bool, compact: bool = False
) -> tuple[tuple[float, float, str], ...]:
    if compact:
        return (
            (12.2, 41.8, "eyes closed,\neyes open"),
            (12.2, 36.8, f"{s['n_electrodes']} electrodes"),
            (46.2, 48.5, f"{s['n_feature_types']} types"),
            (46.2, 44.9, f"{s['n_window_features']:,} ({s['window_seconds']}-s windows)"),
            (46.2, 39.8, f"{s['n_recording_features']:,} (summarised\nover windows)"),
            (81.2, 47.4, f"{s['n_analysis_kinds']} kinds\nof analysis"),
            (81.2, 41.7, f"{s['n_models']} models"),
            (16.2, 8.1, f"{s['n_cv_folds']}-fold, grouped\nby child or pair"),
            (16.2, 2.5, "scored by a model\nthat never saw it"),
            (48.4, 6.9, "highest AUC\nin each group"),
            (80.5, 8.1, "same search on"),
            (80.5, 3.1, f"{s['n_shuffles']:,} shuffled\ndiagnoses"),
        )
    if wrap:
        return (
            (12.2, 42.4, "eyes closed,\neyes open"),
            (12.2, 37.2, f"{s['n_electrodes']} electrodes"),
            (46.2, 49.4, f"{s['n_feature_types']} types"),
            (46.2, 45.4, f"{s['n_window_features']:,} ({s['window_seconds']}-s windows)"),
            (46.2, 39.8, f"{s['n_recording_features']:,} (summarised\nover windows)"),
            (81.2, 48.8, f"{s['n_analysis_kinds']} kinds\nof analysis"),
            (81.2, 42.6, f"{s['n_models']} models"),
            (16.2, 6.4, f"{s['n_cv_folds']}-fold, grouped\nby child or pair"),
            (16.2, 0.2, "scored by a model\nthat never saw it"),
            (48.4, 5.8, "highest AUC\nin each group"),
            (80.5, 6.4, "same search on"),
            (80.5, 1.4, f"{s['n_shuffles']:,} shuffled\ndiagnoses"),
        )
    return (
        (12.2, 42.4, "eyes closed, eyes open"),
        (12.2, 38.8, f"{s['n_electrodes']} electrodes"),
        (45.2, 49.4, f"{s['n_feature_types']} types"),
        (45.2, 45.4, f"{s['n_window_features']:,} ({s['window_seconds']}-s windows)"),
        (45.2, 41.4, f"{s['n_recording_features']:,} (summarised over windows)"),
        (81.2, 48.8, f"{s['n_analysis_kinds']} kinds of analysis"),
        (81.2, 44.2, f"{s['n_models']} models"),
        (16.2, 7.2, f"{s['n_cv_folds']}-fold, grouped by child or pair"),
        (16.2, 4.2, "scored by a model"),
        (16.2, 1.4, "that never saw it"),
        (48.4, 6.6, "highest AUC in each group"),
        (80.5, 6.6, "same search on"),
        (80.5, 3.2, f"{s['n_shuffles']:,} shuffled diagnoses"),
    )


def draw_workflow_panel(ax: Axes, panel_cfg: Mapping[str, Any], s: Mapping[str, Any]) -> None:
    """Draw the monochrome analysis workflow schematic directly from ``schematic_counts``."""
    compact = bool(require_key(panel_cfg, "compact", "workflow_panel"))
    wrap = bool(require_key(panel_cfg, "wrap_labels", "workflow_panel"))
    ylim = (0.0, 54.0) if compact else (-2.4 if wrap else 0.0, 56.0)
    ax.set(xlim=(0.0, 95.0), ylim=ylim, xticks=[], yticks=[])
    ax.axis("off")
    ax.set_title(str(require_key(panel_cfg, "title", "workflow_panel")))
    _draw_wave_and_folds(ax, int(s["n_cv_folds"]), compact=compact)
    _draw_peak_and_null(ax, compact=compact)

    x_desc = 46.2 if wrap else 45.2
    y_top, y_bot = (52.3, 20.1) if compact else (54.0, 19.6)
    headers = (
        (12.2, y_top, "Resting EEG"),
        (x_desc, y_top, "Descriptors"),
        (81.2, y_top, f"{s['n_analyses_total']:,} analyses"),
        (16.2, y_bot, "Unseen children"),
        (48.4, y_bot, "Best analysis"),
        (80.5, y_bot, "Chance"),
    )
    for x, y, txt in headers:
        ax.text(x, y, txt, fontsize=font_pt("subhead"), fontweight="bold", color=INK, **_CENTER)
    ls_body = 1.02 if compact else 1.08
    for x, y, txt in _body_items(s, wrap=wrap, compact=compact):
        ax.text(x, y, txt, color=COL_CHARCOAL, linespacing=ls_body, **_CENTER)
    y_ta, y_ba = (47.2, 14.6) if compact else (47.4, 13.8)
    y_in0, y_in1 = (23.4, 22.0) if compact else (23.0, 21.6)
    arrows = (
        ((23.0, y_ta), (27.6, y_ta)),
        ((63.0 if wrap else 61.6, y_ta), (67.2 if wrap else 65.8, y_ta)),
        ((29.2, y_ba), (34.4, y_ba)),
        ((61.2, y_ba), (66.4, y_ba)),
        ((16.2, y_in0), (16.2, y_in1)),
    )
    for p0, p1 in arrows:
        _arrow(ax, p0, p1)
    y_r1, y_r2 = (34.0, 24.4) if compact else (34.4, 24.4)
    y_br0, y_br1 = (30.6, 28.4) if compact else (30.8, 28.6)
    for xb in (16.2, 41.0):
        _arrow(ax, (xb, y_br0), (xb, y_br1), scale=5.5)
    y_drop0, y_drop1 = (39.3, 22.8) if compact else (38.0, 22.5)
    _ortho(ax, [(81.2, y_drop0), (81.2, y_r1), (16.2, y_r1), (16.2, y_drop1)])
    _ortho(ax, [(41.0, y_r1), (41.0, y_r2), (16.2, y_r2)])
    ax.scatter([41.0, 16.2], [y_r1, y_r2], s=4.8, color=COL_CHARCOAL, zorder=4.2)
    lbl_pt = font_pt("label")
    ax.text(
        18.0,
        29.5 if compact else 29.8,
        "Not matched",
        fontsize=lbl_pt,
        fontweight="bold",
        color=INK,
        **_LEFT,
    )
    ax.text(
        42.8,
        31.3 if compact else (31.6 if wrap else 31.2),
        "Matched pairs",
        fontsize=lbl_pt,
        fontweight="bold",
        color=INK,
        **_LEFT,
    )
    cov_txt = (
        "sex, age, epilepsy,\ndrug-resistant epilepsy, autism"
        if wrap
        else "sex, age, epilepsy, drug-resistant epilepsy, autism"
    )
    ax.text(
        42.8,
        26.6 if compact else (26.8 if wrap else 27.4),
        cov_txt,
        color=COL_GREY,
        linespacing=1.02 if compact else 1.06,
        **_LEFT,
    )
