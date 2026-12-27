"""Monochrome analysis workflow schematic panel."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import matplotlib.patches as mpatches
import numpy as np
from matplotlib.axes import Axes
from matplotlib.path import Path as MplPath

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


def _draw_wave_and_folds(ax: Axes, n_folds: int, fold_labels: Mapping[str, str]) -> None:
    t = np.linspace(0.0, 1.0, 160)
    x = 5.45 + t * 13.5
    w1 = 48.2 + 0.78 * (0.72 * np.sin(10 * np.pi * t + 0.2) + 0.28 * np.sin(20 * np.pi * t))
    w2 = 46.2 + 0.58 * (
        0.48 * np.sin(15 * np.pi * t + 1.0)
        + 0.36 * np.sin(26 * np.pi * t + 0.4)
        + 0.16 * np.cos(6 * np.pi * t)
    )
    ax.plot(x, w1, color=INK, lw=0.78, solid_capstyle="round", zorder=3)
    ax.plot(x, w2, color=COL_GREY, lw=0.72, solid_capstyle="round", zorder=3)

    n_tr, bw, x0, y0 = n_folds - 1, (19.6 - (n_folds - 1) * 0.65) / n_folds, 6.4, 14.6
    for idx in range(n_folds):
        is_te = idx >= n_tr
        fc, ls = (SURFACE, (0, (2.2, 1.4))) if is_te else (COL_PALE_GREY, "-")
        rect = mpatches.Rectangle(
            (x0 + idx * (bw + 0.65), y0),
            bw,
            2.6,
            fc=fc,
            ec=COL_CHARCOAL,
            lw=0.70,
            ls=ls,
            zorder=3.0,
        )
        ax.add_patch(rect)
    ax.text(
        x0 + (n_tr * bw + (n_tr - 1) * 0.65) / 2.0,
        y0 - 2.1,
        str(fold_labels["train"]),
        color=COL_GREY,
        **_CENTER,
    )
    ax.text(
        x0 + n_tr * (bw + 0.65) + bw / 2.0,
        y0 - 2.1,
        str(fold_labels["test"]),
        color=INK,
        fontweight="bold",
        **_CENTER,
    )


def _draw_peak_and_null(ax: Axes) -> None:
    px0, py0, ph = 39.0, 12.2, 4.7
    ax.plot([px0, px0 + 18.8], [py0, py0], color=COL_PALE_SLATE, lw=0.55, zorder=2.2)
    xs = np.linspace(px0 + 0.9, px0 + 17.9, 13)
    rel = np.array([0.16, 0.44, 0.25, 0.56, 0.34, 0.68, 0.22, 0.92, 0.48, 0.30, 0.60, 0.24, 0.40])
    ys, pk = py0 + rel * ph, int(np.argmax(rel))
    m = np.arange(len(xs)) != pk
    ax.scatter(xs[m], ys[m], s=10.5, fc=SURFACE, ec=COL_GREY, lw=0.72, zorder=3.2)
    ax.scatter([xs[pk]], [ys[pk]], s=17.0, fc=INK, ec=INK, lw=0.6, zorder=4.2)
    _arrow(ax, (xs[pk] - 4.4, ys[pk] + 0.7), (xs[pk] - 0.9, ys[pk] + 0.1), scale=5.5)

    cx0, cy0, ch, p95_h = 71.1, 12.2, 4.4, 4.7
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


def draw_workflow_panel(ax: Axes, panel_cfg: Mapping[str, Any], s: Mapping[str, Any]) -> None:
    """Draw the monochrome analysis workflow schematic directly from ``schematic_counts``."""
    ax.set(xlim=(0.0, 95.0), ylim=(0.0, 54.0))
    ax.axis("off")
    ax.set_title(str(panel_cfg["title"]))
    _draw_wave_and_folds(ax, int(s["n_cv_folds"]), panel_cfg["fold_labels"])
    _draw_peak_and_null(ax)

    header_coords = (
        (12.2, 52.3),
        (46.2, 52.3),
        (81.2, 52.3),
        (16.2, 20.1),
        (48.4, 20.1),
        (80.5, 20.1),
    )
    for (x, y), tpl in zip(header_coords, panel_cfg["headers"], strict=True):
        txt = str(tpl).format(**s)
        ax.text(x, y, txt, fontsize=font_pt("subhead"), fontweight="bold", color=INK, **_CENTER)

    body_coords = (
        (12.2, 41.8),
        (12.2, 36.8),
        (46.2, 48.5),
        (46.2, 44.9),
        (46.2, 39.8),
        (81.2, 47.4),
        (81.2, 41.7),
        (17.5, 8.1),
        (16.2, 2.5),
        (48.4, 6.9),
        (80.5, 8.1),
        (80.5, 3.1),
    )
    for (x, y), tpl in zip(body_coords, panel_cfg["body_items"], strict=True):
        ax.text(x, y, str(tpl).format(**s), color=COL_CHARCOAL, linespacing=1.02, **_CENTER)

    arrows = (
        ((23.0, 47.2), (27.6, 47.2)),
        ((63.0, 47.2), (67.2, 47.2)),
        ((29.2, 14.6), (34.4, 14.6)),
        ((61.2, 14.6), (66.4, 14.6)),
        ((16.2, 23.4), (16.2, 22.0)),
    )
    for p0, p1 in arrows:
        _arrow(ax, p0, p1)
    for xb in (16.2, 41.0):
        _arrow(ax, (xb, 30.6), (xb, 28.4), scale=5.5)
    _ortho(ax, [(81.2, 39.3), (81.2, 34.0), (16.2, 34.0), (16.2, 22.8)])
    _ortho(ax, [(41.0, 34.0), (41.0, 24.4), (16.2, 24.4)])
    ax.scatter([41.0, 16.2], [34.0, 24.4], s=4.8, color=COL_CHARCOAL, zorder=4.2)

    lbl_pt = font_pt("label")
    branches = panel_cfg["branch_labels"]
    ax.text(
        18.0,
        29.5,
        str(branches["unmatched"]),
        fontsize=lbl_pt,
        fontweight="bold",
        color=INK,
        **_LEFT,
    )
    ax.text(
        42.8, 31.3, str(branches["matched"]), fontsize=lbl_pt, fontweight="bold", color=INK, **_LEFT
    )
    ax.text(42.8, 26.6, str(branches["covariates"]), color=COL_GREY, linespacing=1.02, **_LEFT)
