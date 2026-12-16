"""Assemble decoding summary figures from YAML configuration and derived tables."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from coco_pipe.io import read_json, read_table
from matplotlib.figure import Figure

from eeg_adhd_epilepsy.analysis.decoding_summary import (
    assert_no_identifiers,
    classify_guessing_position,
)
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config
from eeg_adhd_epilepsy.viz.child_histograms_panel import draw_child_histograms_panel
from eeg_adhd_epilepsy.viz.cloud_panel import draw_cloud_panel
from eeg_adhd_epilepsy.viz.cohort_panel import draw_cohort_panel
from eeg_adhd_epilepsy.viz.decoding_style import MM_PER_INCH, SURFACE, pub_style
from eeg_adhd_epilepsy.viz.score_panel import draw_score_panel
from eeg_adhd_epilepsy.viz.utils import save_fig
from eeg_adhd_epilepsy.viz.workflow_panel import draw_workflow_panel

__all__ = ["build_decoding_figure", "build_fair_score_figure", "load_figure_tables", "main"]

_SCOPE_LABELS = {
    "EC_baseline": "Eyes closed",
    "EO_baseline": "Eyes open",
    "pooled": "Both eye states",
}
_PANEL_TABLES = {
    "cohort": ("cohort_counts",),
    "workflow": ("schematic_counts",),
    "score": ("chance_summary",),
    "histograms": ("histogram_data",),
    "cloud": ("analysis_summaries", "chance_summary"),
}
_SERIES_NAME = {
    (True, "descriptors"): "matched_eeg",
    (False, "descriptors"): "unmatched_eeg",
    (False, "metadata"): "covariates_only",
}


def _resolve(base: Path, raw: str | Path) -> Path:
    path = Path(str(raw)).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_figure_tables(config: Mapping[str, Any]) -> dict[str, Any]:
    """Read each derived table required by ``config['panels']`` once via ``coco_pipe.io``."""
    needed = {n for p in config["panels"] for n in _PANEL_TABLES.get(str(p["type"]), ())}
    paths, tables = config["paths"], {}
    for name in needed:
        if name not in paths:
            continue
        p = Path(paths[name])
        if name in ("analysis_summaries", "chance_summary"):
            df = read_table(p, drop_all_empty=False)
            if name == "chance_summary" and "matched" in df:
                df["matched"] = df["matched"].astype(bool)
            if name == "analysis_summaries" and (
                "guessing_position" not in df or df["guessing_position"].isna().any()
            ):
                df["guessing_position"] = classify_guessing_position(
                    df["n_children"].to_numpy(float), df["child_auc"].to_numpy(float)
                )
            tables[name] = df
        elif name == "cohort_counts":
            raw = read_json(p)
            upset = pd.DataFrame(raw["upset"])
            assert_no_identifiers(upset.columns, str(p))
            tables[name] = {**raw, "upset": upset, "source_file": str(p)}
        elif name == "histogram_data":
            h_out = {}
            for k, info in read_json(p).items():
                assert_no_identifiers(list(info), str(p))
                h_out[str(k)] = {
                    **info,
                    "labels": np.asarray(info["labels"], int),
                    "scores": np.asarray(info["scores"], float),
                    "source_file": str(p),
                }
            tables[name] = h_out
        elif name == "schematic_counts":
            tables[name] = {**read_json(p), "source_file": str(p)}
    return tables


def _score_numbers(
    pcfg: Mapping[str, Any], chance_df: pd.DataFrame, src: str
) -> list[dict[str, Any]]:
    pid = str(pcfg["id"])
    scopes = [tuple(s) for s in pcfg.get("scopes", list(_SCOPE_LABELS.items()))]
    idx = chance_df.set_index(["cohort", "target", "matched", "scope", "kind"])
    rows: list[dict[str, Any]] = []
    for spec in pcfg["rows"]:
        coh, tgt, skip = (
            spec.get("cohort"),
            str(spec["target"]),
            set(spec.get("scopes_not_run", ())),
        )
        for c_i, (sc, sc_lbl) in enumerate(scopes):
            if coh is None or sc in skip:
                continue
            for (is_mat, kind), s_name in _SERIES_NAME.items():
                key = (str(coh), tgt, is_mat, sc, kind)
                if key not in idx.index:
                    continue
                hit = idx.loc[key]
                r = (hit.iloc[0] if isinstance(hit, pd.DataFrame) else hit).to_dict()
                if kind != "descriptors":
                    r.update(chance_p95=float("nan"), p_highest=float("nan"), above_chance=False)
                r.update(
                    panel=pid,
                    subpanel=f"{pid}{c_i + 1}",
                    scope=sc,
                    scope_label=sc_lbl,
                    row_label=str(spec["label"]),
                    group_key=str(spec.get("group_key", "")),
                    cohort=str(coh),
                    target=tgt,
                    series=s_name,
                    matched=is_mat,
                    kind=kind,
                    source_file=src,
                )
                rows.append(r)
    return rows


def _build_figure_numbers(config: Mapping[str, Any], tables: Mapping[str, Any]) -> pd.DataFrame:
    paths, rows = config["paths"], []
    for pcfg in config["panels"]:
        pid, ptype = str(pcfg["id"]), str(pcfg["type"])
        if ptype == "cohort":
            c, src = tables["cohort_counts"], str(paths["cohort_counts"])
            items = (
                ("Children recorded", c["raw_total"]),
                ("Analysed", c["analysed_total"]),
                ("Excluded", c["excluded_total"]),
            )
            rows.extend(
                {"panel": pid, "metric": k, "value": int(v), "source_file": src} for k, v in items
            )
        elif ptype == "workflow":
            src, skip = str(paths["schematic_counts"]), {"source_file", "coverage_fraction"}
            rows.extend(
                {"panel": pid, "metric": k, "value": v, "source_file": src}
                for k, v in tables["schematic_counts"].items()
                if k not in skip
            )
        elif ptype == "score":
            rows.extend(
                _score_numbers(pcfg, tables["chance_summary"], str(paths["chance_summary"]))
            )
        elif ptype == "histograms":
            h_map, src = tables["histogram_data"], str(paths["histogram_data"])
            for i, spec in enumerate(pcfg["groups"]):
                clean = {
                    k: v
                    for k, v in h_map[str(spec["group_key"])].items()
                    if k not in {"labels", "scores"}
                }
                rows.append(
                    {"panel": pid, "subpanel": f"{pid}{i + 1}", **clean, "source_file": src}
                )
        elif ptype == "cloud":
            df, src = tables["analysis_summaries"], str(paths["analysis_summaries"])
            sub = df.loc[
                (df["target"] == str(pcfg["target"]))
                & (df["kind"] == str(pcfg.get("kind", "descriptors")))
            ]
            n_tot = max(1, len(sub))
            for pos in ("inside", "above", "below"):
                cnt = int((sub["guessing_position"] == pos).sum())
                rows.append(
                    {
                        "panel": pid,
                        "metric": f"n_{pos}_guessing",
                        "value": cnt,
                        "pct": round(100.0 * cnt / n_tot, 4),
                        "source_file": src,
                    }
                )
    return pd.DataFrame(rows)


def _draw_panel(
    fig: Figure,
    pcfg: Mapping[str, Any],
    tables: Mapping[str, Any],
    by_id: Mapping[str, Mapping[str, Any]],
    *,
    show_fair: bool | None = None,
) -> None:
    l_x, r_x, t_y, b_y = (float(v) for v in pcfg["box"])
    gs = gridspec.GridSpec(1, 1, figure=fig, left=l_x, right=r_x, top=t_y, bottom=b_y)
    tx = (
        0.0
        if "title_left" not in pcfg
        else (float(pcfg["title_left"]) - l_x) / max(1e-6, r_x - l_x)
    )
    ptype = str(pcfg["type"])
    if ptype == "cohort":
        draw_cohort_panel(fig, gs[0, 0], pcfg, tables["cohort_counts"])
    elif ptype == "workflow":
        draw_workflow_panel(fig.add_subplot(gs[0, 0]), pcfg, tables["schematic_counts"])
    elif ptype == "score":
        draw_score_panel(
            fig, gs[0, 0], pcfg, tables["chance_summary"], title_x=tx, show_fair=show_fair
        )
    elif ptype == "histograms":
        draw_child_histograms_panel(fig, gs[0, 0], pcfg, tables["histogram_data"], title_x=tx)
    elif ptype == "cloud":
        pk_cfg = by_id.get(str(pcfg.get("peaks_from_panel", "")))
        draw_cloud_panel(
            fig.add_subplot(gs[0, 0]),
            pcfg,
            tables["analysis_summaries"],
            tables.get("chance_summary"),
            pk_cfg,
            title_x=tx,
        )
    else:
        raise ValueError(f"Unknown panel type: {ptype!r}")


def _save_pair(
    fig: Figure,
    out_dir: Path,
    stem: str,
    *,
    pdf_dpi: int = 400,
    png_dpi: int = 300,
) -> tuple[Path, Path]:
    pdf_p = save_fig(fig, out_dir / f"{stem}.pdf", dpi=pdf_dpi, bbox_inches=None, close=False)
    png_p = save_fig(fig, out_dir / f"{stem}.png", dpi=png_dpi, bbox_inches=None, close=True)
    return pdf_p, png_p


def build_decoding_figure(
    config: Mapping[str, Any], tables: Mapping[str, Any]
) -> tuple[Path, Path, Path]:
    """Render every configured panel directly from ``tables`` and write the audit CSV."""
    fcfg, out = config["figure"], config["outputs"]
    figsize = (float(fcfg["width_mm"]) / MM_PER_INCH, float(fcfg["height_mm"]) / MM_PER_INCH)
    pdf_dpi = int(fcfg.get("pdf_dpi", fcfg.get("dpi", 400)))
    png_dpi = int(fcfg.get("png_dpi", fcfg.get("dpi", 300)))
    by_id = {str(p["id"]): p for p in config["panels"]}
    with pub_style(fcfg):
        fig = plt.figure(figsize=figsize, facecolor=SURFACE)
        for pcfg in config["panels"]:
            _draw_panel(fig, pcfg, tables, by_id)
        pdf_p, png_p = _save_pair(
            fig, out["output_dir"], out["figure_stem"], pdf_dpi=pdf_dpi, png_dpi=png_dpi
        )
    nums = _build_figure_numbers(config, tables)
    csv_p = Path(out["numbers_csv"])
    csv_p.parent.mkdir(parents=True, exist_ok=True)
    assert_no_identifiers(nums.columns, str(csv_p))
    cols = (
        ["panel", *(c for c in nums.columns if c != "panel")]
        if "panel" in nums
        else list(nums.columns)
    )
    nums[cols].to_csv(csv_p, index=False)
    return pdf_p, png_p, csv_p


def build_fair_score_figure(
    config: Mapping[str, Any], tables: Mapping[str, Any]
) -> tuple[Path, Path]:
    """Render all score panels from ``config`` with five-part fair scores and 95% CIs enabled."""
    panels = [p for p in config["panels"] if str(p["type"]) == "score"]
    fcfg = config["figure"]
    w_in = float(fcfg["width_mm"]) / MM_PER_INCH
    h_in = max(86.0, 26.0 + 12.0 * sum(len(p["rows"]) for p in panels)) / MM_PER_INCH
    pdf_dpi = int(fcfg.get("pdf_dpi", fcfg.get("dpi", 400)))
    png_dpi = int(fcfg.get("png_dpi", fcfg.get("dpi", 300)))
    out = config["outputs"]
    with pub_style(fcfg):
        fig = plt.figure(figsize=(w_in, h_in), facecolor=SURFACE)
        n = max(1, len(panels))
        span = (0.90 - 0.12 - 0.08 * (n - 1)) / n
        for i, pcfg in enumerate(panels):
            top = 0.90 - i * (span + 0.08)
            box = [float(pcfg["box"][0]), float(pcfg["box"][1]), top, top - span]
            _draw_panel(fig, {**pcfg, "box": box}, tables, {}, show_fair=True)
        return _save_pair(
            fig, out["output_dir"], out["fair_twin_stem"], pdf_dpi=pdf_dpi, png_dpi=png_dpi
        )


def main(argv: Sequence[str] | None = None) -> tuple[Path, Path, Path]:
    """CLI entry point registered as ``eeg-decoding-figure``."""
    p = argparse.ArgumentParser(description="Render a decoding summary figure from YAML config.")
    p.add_argument("--config", type=Path, required=True)
    cfg_file = Path(p.parse_args(argv).config).expanduser().resolve()
    raw = load_yaml_config(cfg_file)
    base = cfg_file.parent
    out_raw = raw["outputs"]
    out_dir, stem = _resolve(base, out_raw["output_dir"]), str(out_raw["figure_stem"])
    nums = out_raw.get("numbers_csv")
    cfg = {
        "paths": {k: _resolve(base, v) for k, v in raw["paths"].items() if v is not None},
        "figure": dict(raw["figure"]),
        "outputs": {
            "output_dir": out_dir,
            "figure_stem": stem,
            "numbers_csv": _resolve(base, nums) if nums else out_dir / f"{stem}_numbers.csv",
            "write_fair_twin": bool(out_raw.get("write_fair_twin", False)),
            "fair_twin_stem": str(out_raw.get("fair_twin_stem") or f"{stem}_fair"),
        },
        "panels": list(raw["panels"]),
    }
    tables = load_figure_tables(cfg)
    outputs = build_decoding_figure(cfg, tables)
    if cfg["outputs"]["write_fair_twin"]:
        build_fair_score_figure(cfg, tables)
    return outputs


if __name__ == "__main__":
    main()
