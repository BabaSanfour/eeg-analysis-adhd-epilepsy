"""Assemble decoding summary figures from YAML configuration and derived tables."""

from __future__ import annotations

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
    classify_curve_position,
    classify_guessing_position,
)
from eeg_adhd_epilepsy.io import write_table
from eeg_adhd_epilepsy.io.report_paths import parse_report_cli, resolve_report_path
from eeg_adhd_epilepsy.viz.child_histograms_panel import draw_child_histograms_panel
from eeg_adhd_epilepsy.viz.cloud_panel import draw_cloud_panel
from eeg_adhd_epilepsy.viz.cohort_panel import draw_cohort_panel
from eeg_adhd_epilepsy.viz.decoding_style import (
    MM_PER_INCH,
    SURFACE,
    draw_bottom_legend,
    pub_style,
)
from eeg_adhd_epilepsy.viz.score_panel import draw_score_panel, resolve_score_panel_entries
from eeg_adhd_epilepsy.viz.utils import save_fig
from eeg_adhd_epilepsy.viz.workflow_panel import draw_workflow_panel

__all__ = ["build_decoding_figure", "build_fair_score_figure", "load_figure_tables", "main"]

_PANEL_TABLES = {
    "cohort": ("cohort_counts",),
    "workflow": ("schematic_counts",),
    "score": ("chance_summary",),
    "histograms": ("histogram_data",),
    "cloud": ("analysis_summaries", "chance_summary", "null_curves"),
}


def _read_table_or_list(raw: Path | str | Sequence[Path | str]) -> pd.DataFrame:
    items = [raw] if isinstance(raw, (Path, str)) else list(raw)
    frames = [read_table(Path(item), drop_all_empty=False) for item in items]
    return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]


def _format_source(raw: Path | str | Sequence[Path | str]) -> str:
    return "; ".join(str(x) for x in ([raw] if isinstance(raw, (Path, str)) else raw))


def load_figure_tables(config: Mapping[str, Any]) -> dict[str, Any]:
    """Read each derived table required by ``config['panels']`` once via ``coco_pipe.io``."""
    needed = {n for p in config["panels"] for n in _PANEL_TABLES.get(str(p["type"]), ())}
    if "variant_chance_summary" in config.get("paths", {}):
        needed.add("variant_chance_summary")
    refs = config.get("outputs", {}).get("reference_clouds", ())
    req_c = [
        str(x["null_curve_key"]) for x in (*config["panels"], *refs) if x.get("null_curve_key")
    ]
    paths, tables = config["paths"], {}
    for name in needed:
        if not paths.get(name):
            continue
        raw_p = paths[name]
        if name in ("analysis_summaries", "chance_summary", "variant_chance_summary"):
            df = _read_table_or_list(raw_p)
            if name != "analysis_summaries" and "matched" in df:
                df["matched"] = df["matched"].astype(bool)
            if name == "analysis_summaries" and (
                "guessing_position" not in df or df["guessing_position"].isna().any()
            ):
                df["guessing_position"] = classify_guessing_position(
                    df["n_children"].to_numpy(float), df["child_auc"].to_numpy(float)
                )
            key = "chance_summary" if name == "variant_chance_summary" else name
            tables[key] = pd.concat([tables[key], df], ignore_index=True) if key in tables else df
        elif name == "cohort_counts":
            p = Path(raw_p)
            raw = read_json(p)
            upset = pd.DataFrame(raw["upset"])
            assert_no_identifiers(upset.columns, str(p))
            tables[name] = {**raw, "upset": upset, "source_file": str(p)}
        elif name == "histogram_data":
            p = Path(raw_p)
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
            p = Path(raw_p)
            tables[name] = {**read_json(p), "source_file": str(p)}
        elif name == "null_curves" and Path(raw_p).exists():
            tables[name] = read_json(Path(raw_p))
    if missing := [k for k in req_c if k not in (tables.get("null_curves") or {})]:
        raise KeyError(f"Missing required null_curves entries: {missing}.")
    return tables


def _score_numbers(
    pcfg: Mapping[str, Any], chance_df: pd.DataFrame, src: str, *, row_type: str | None = None
) -> list[dict[str, Any]]:
    pid, meta_lbl = str(pcfg["id"]), str(pcfg.get("metadata_label", "Matching variables only"))
    s_lbls = {
        "matched_eeg": "EEG, matched",
        "unmatched_eeg": "EEG, not matched",
        "matching_variables_only": meta_lbl,
    }
    scopes, cells = resolve_score_panel_entries(pcfg, chance_df)
    sc_idx = {sc: (idx, lbl) for idx, (sc, lbl) in enumerate(scopes)}
    rows: list[dict[str, Any]] = []
    for r_i, spec in enumerate(pcfg["rows"]):
        for sc, (c_i, sc_lbl) in sc_idx.items():
            for _, s_name, is_mat, kind, hit in cells[(r_i, sc)]:
                r = hit.to_dict()
                if kind != "descriptors":
                    r.update(chance_p95=float("nan"), p_highest=float("nan"), above_chance=False)
                rc = r.get("counts_label")
                ok_rc = rc is not None and pd.notna(rc) and str(rc).strip()
                cnt = (
                    str(rc).strip().replace(" / ", "/")
                    if ok_rc
                    else f"{int(round(r['n_pos_best']))}/{int(round(r['n_neg_best']))}"
                )
                r.update(
                    **({"row_type": row_type} if row_type is not None else {}),
                    panel=pid,
                    subpanel=f"{pid}{c_i + 1}",
                    scope=sc,
                    scope_label=sc_lbl,
                    row_label=str(spec["label"]),
                    group_key=str(spec.get("group_key", "")),
                    series=s_name,
                    series_label=s_lbls.get(s_name, s_name),
                    matched=is_mat,
                    kind=kind,
                    counts_label=cnt,
                    source_file=src,
                )
                rows.append(r)
    return rows


def _cloud_summary_row(
    pid: str, target: str, kind: str, df: pd.DataFrame, src: str, curve: Mapping[str, Any] | None
) -> dict[str, Any]:
    sub = df.loc[(df["target"] == target) & (df["kind"] == kind)].dropna(
        subset=["cohort", "n_children", "child_auc"]
    )
    pos = classify_curve_position(
        sub["n_children"].to_numpy(float), sub["child_auc"].to_numpy(float), curve=curve
    )
    n_tot = max(1, len(sub))
    n_a, n_b, n_i = (int(np.sum(pos == k)) for k in ("above", "below", "inside"))
    p_a, p_b, p_i = (round(100.0 * c / n_tot, 4) for c in (n_a, n_b, n_i))
    if curve is None:
        cdesc = "binary_equal_group_0.5_pm_1.96_sqrt((N+1)/(3N^2))"
    else:
        sh = "_".join(f"{float(s):.3f}" for s in curve.get("shares", ()))
        cdesc = f"empirical_ovr_{int(curve.get('n_shuffles', 4000))}_shuffles_shares_{sh}"
    n_min, n_max = (
        (int(sub["n_children"].min()), int(sub["n_children"].max())) if not sub.empty else (0, 0)
    )
    return {
        "panel": pid,
        "row_type": "cloud_summary",
        "target": target,
        "row_label": f"{int(sub['cohort'].nunique())} cohorts ({len(sub)} analyses)",
        "scope": "all_scopes",
        "scope_label": f"N={n_min}..{n_max}",
        "matched": "both",
        "highest_auc": float(sub["child_auc"].max()) if not sub.empty else float("nan"),
        "above_chance": True,
        "n_analyses_kept": len(sub),
        "counts_label": f"above={n_a} ({p_a:.2f}%), below={n_b} ({p_b:.2f}%)",
        "n_children_best": n_max,
        "n_above_upper_curve": n_a,
        "pct_above_upper_curve": p_a,
        "n_below_lower_curve": n_b,
        "pct_below_lower_curve": p_b,
        "n_inside_curves": n_i,
        "pct_inside_curves": p_i,
        "chance_curve_used": cdesc,
        "source_file": src,
    }


def _build_figure_numbers(config: Mapping[str, Any], tables: Mapping[str, Any]) -> pd.DataFrame:
    paths, rows = config["paths"], []
    num_fmt = str(config.get("outputs", {}).get("numbers_format", "standard"))
    null_curves = tables.get("null_curves") or {}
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
                _score_numbers(
                    pcfg,
                    tables["chance_summary"],
                    _format_source(paths["chance_summary"]),
                    row_type="score" if num_fmt == "cloud_summary" else None,
                )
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
            df, src = tables["analysis_summaries"], _format_source(paths["analysis_summaries"])
            target, kind = str(pcfg["target"]), str(pcfg.get("kind", "descriptors"))
            if num_fmt == "cloud_summary" or pcfg.get("numbers_format") == "cloud_summary":
                ck = pcfg.get("null_curve_key")
                rows.append(
                    _cloud_summary_row(
                        pid, target, kind, df, src, null_curves.get(str(ck)) if ck else None
                    )
                )
            else:
                sub = df.loc[(df["target"] == target) & (df["kind"] == kind)]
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
    if "analysis_summaries" in tables:
        df, src = tables["analysis_summaries"], _format_source(paths["analysis_summaries"])
        for ref in config.get("outputs", {}).get("reference_clouds", ()):
            ck = ref.get("null_curve_key")
            crv = null_curves[str(ck)] if ck is not None else None
            rows.append(
                _cloud_summary_row(
                    str(ref["id"]),
                    str(ref["target"]),
                    str(ref.get("kind", "descriptors")),
                    df,
                    src,
                    crv,
                )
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
            null_curves=tables.get("null_curves"),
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
        for ax in fig.axes:
            if not ax.axison:
                ax.set_xticks([])
                ax.set_yticks([])
        if leg_cfg := fcfg.get("bottom_legend"):
            draw_bottom_legend(fig, leg_cfg, float(fcfg["width_mm"]))
        pdf_p, png_p = _save_pair(
            fig, out["output_dir"], out["figure_stem"], pdf_dpi=pdf_dpi, png_dpi=png_dpi
        )
    nums = _build_figure_numbers(config, tables)
    csv_p = Path(out["numbers_csv"])
    assert_no_identifiers(nums.columns, str(csv_p))
    cols = (
        ["panel", *(c for c in nums.columns if c != "panel")]
        if "panel" in nums
        else list(nums.columns)
    )
    write_table(nums[cols], csv_p)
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
    raw, cfg_file, paths, out_dir, has_out = parse_report_cli(argv, "Render a decoding figure.")
    out_raw, base = raw["outputs"], cfg_file.parent
    stem, nums = str(out_raw["figure_stem"]), out_raw.get("numbers_csv")
    if has_out:
        nums_p = out_dir / (Path(str(nums)).name if nums else f"{stem}_numbers.csv")
    else:
        nums_p = resolve_report_path(base, nums) if nums else out_dir / f"{stem}_numbers.csv"
    outputs = {
        "output_dir": out_dir,
        "figure_stem": stem,
        "numbers_csv": nums_p,
        "numbers_format": str(out_raw.get("numbers_format", "standard")),
        "reference_clouds": list(out_raw.get("reference_clouds", ())),
        "write_fair_twin": bool(out_raw.get("write_fair_twin", False)),
        "fair_twin_stem": str(out_raw.get("fair_twin_stem") or f"{stem}_fair"),
    }
    cfg = {
        "paths": paths,
        "figure": dict(raw["figure"]),
        "outputs": outputs,
        "panels": list(raw["panels"]),
    }
    tables = load_figure_tables(cfg)
    res = build_decoding_figure(cfg, tables)
    if outputs["write_fair_twin"]:
        build_fair_score_figure(cfg, tables)
    return res


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-figure``."""
    main()


if __name__ == "__main__":
    cli()
