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
    classify_curve_position,
    classify_guessing_position,
)
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config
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
    "cloud": ("analysis_summaries", "chance_summary", "null_curves"),
}


def _resolve(base: Path, raw: str | Path, *, derived_dir: Path | None = None) -> Path:
    text = str(raw)
    if derived_dir is not None and text.startswith("derived/"):
        return (derived_dir / text.removeprefix("derived/")).expanduser().resolve()
    path = Path(text).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _resolve_path_or_list(
    base: Path, raw: Any, *, derived_dir: Path | None = None
) -> Path | list[Path]:
    if isinstance(raw, list):
        return [_resolve(base, item, derived_dir=derived_dir) for item in raw]
    return _resolve(base, raw, derived_dir=derived_dir)


def _read_table_or_list(raw: Path | str | Sequence[Path | str]) -> pd.DataFrame:
    items = [raw] if isinstance(raw, (Path, str)) else list(raw)
    frames = [read_table(Path(item), drop_all_empty=False) for item in items]
    return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]


def _format_source(raw: Path | str | Sequence[Path | str]) -> str:
    items = [raw] if isinstance(raw, (Path, str)) else list(raw)
    return "; ".join(str(item) for item in items)


def load_figure_tables(config: Mapping[str, Any]) -> dict[str, Any]:
    """Read each derived table required by ``config['panels']`` once via ``coco_pipe.io``."""
    needed = {n for p in config["panels"] for n in _PANEL_TABLES.get(str(p["type"]), ())}
    if "variant_chance_summary" in config.get("paths", {}):
        needed.add("variant_chance_summary")
    required_curves = [
        str(item["null_curve_key"])
        for item in (*config["panels"], *config.get("outputs", {}).get("reference_clouds", ()))
        if item.get("null_curve_key") is not None
    ]
    paths, tables = config["paths"], {}
    for name in needed:
        if name not in paths or paths[name] is None:
            continue
        raw_p = paths[name]
        if name in ("analysis_summaries", "chance_summary"):
            df = _read_table_or_list(raw_p)
            if name == "chance_summary" and "matched" in df:
                df["matched"] = df["matched"].astype(bool)
            if name == "analysis_summaries" and (
                "guessing_position" not in df or df["guessing_position"].isna().any()
            ):
                df["guessing_position"] = classify_guessing_position(
                    df["n_children"].to_numpy(float), df["child_auc"].to_numpy(float)
                )
            tables[name] = df
        elif name == "variant_chance_summary":
            items = raw_p if isinstance(raw_p, list) else [raw_p]
            extra = [read_table(Path(p), drop_all_empty=False) for p in items]
            if extra:
                ext_df = pd.concat(extra, ignore_index=True)
                if "matched" in ext_df:
                    ext_df["matched"] = ext_df["matched"].astype(bool)
                if "chance_summary" in tables:
                    tables["chance_summary"] = pd.concat(
                        [tables["chance_summary"], ext_df], ignore_index=True
                    )
                else:
                    tables["chance_summary"] = ext_df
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
        elif name == "null_curves":
            p = Path(raw_p)
            if p.exists():
                tables[name] = read_json(p)
            elif required_curves:
                raise FileNotFoundError(
                    f"Missing required null_curves file {p} for keys {required_curves}."
                )
    if required_curves:
        loaded_curves = tables.get("null_curves") or {}
        missing_curves = [k for k in required_curves if k not in loaded_curves]
        if missing_curves:
            raise KeyError(f"Missing required null_curves entries: {missing_curves}.")
    return tables


def _score_numbers(
    pcfg: Mapping[str, Any],
    chance_df: pd.DataFrame,
    src: str,
    *,
    row_type: str | None = None,
) -> list[dict[str, Any]]:
    pid = str(pcfg["id"])
    meta_lbl = str(pcfg.get("metadata_label", "Matching variables only"))
    series_labels = {
        "matched_eeg": "EEG, matched",
        "unmatched_eeg": "EEG, not matched",
        "matching_variables_only": meta_lbl,
    }
    scopes, cells = resolve_score_panel_entries(pcfg, chance_df)
    scope_idx = {sc: (idx, lbl) for idx, (sc, lbl) in enumerate(scopes)}
    rows: list[dict[str, Any]] = []
    for r_i, spec in enumerate(pcfg["rows"]):
        coh = spec.get("cohort")
        tgt = str(spec["target"])
        for sc, (c_i, sc_lbl) in scope_idx.items():
            for _, s_name, is_mat, kind, hit in cells[(r_i, sc)]:
                r = hit.to_dict()
                if kind != "descriptors":
                    r.update(chance_p95=float("nan"), p_highest=float("nan"), above_chance=False)
                raw_cnt = r.get("counts_label")
                cnt_str = (
                    str(raw_cnt).strip().replace(" / ", "/")
                    if raw_cnt is not None and pd.notna(raw_cnt) and str(raw_cnt).strip()
                    else f"{int(round(r['n_pos_best']))}/{int(round(r['n_neg_best']))}"
                )
                r.update(
                    panel=pid,
                    **({"row_type": row_type} if row_type is not None else {}),
                    subpanel=f"{pid}{c_i + 1}",
                    scope=sc,
                    scope_label=sc_lbl,
                    row_label=str(spec["label"]),
                    group_key=str(spec.get("group_key", "")),
                    cohort=str(coh),
                    target=tgt,
                    series=s_name,
                    series_label=series_labels.get(s_name, s_name),
                    matched=is_mat,
                    kind=kind,
                    counts_label=cnt_str,
                    source_file=src,
                )
                rows.append(r)
    return rows


def _cloud_summary_row(
    pid: str,
    target: str,
    kind: str,
    df: pd.DataFrame,
    src: str,
    curve: Mapping[str, Any] | None,
) -> dict[str, Any]:
    sub = df.loc[(df["target"] == target) & (df["kind"] == kind)].dropna(
        subset=["cohort", "n_children", "child_auc"]
    )
    pos = classify_curve_position(
        sub["n_children"].to_numpy(float),
        sub["child_auc"].to_numpy(float),
        curve=curve,
    )
    n_tot = max(1, len(sub))
    n_abv = int(np.sum(pos == "above"))
    n_bel = int(np.sum(pos == "below"))
    n_in = int(np.sum(pos == "inside"))
    pct_abv = round(100.0 * n_abv / n_tot, 4)
    pct_bel = round(100.0 * n_bel / n_tot, 4)
    pct_in = round(100.0 * n_in / n_tot, 4)
    if curve is None:
        curve_desc = "binary_equal_group_0.5_pm_1.96_sqrt((N+1)/(3N^2))"
    else:
        shares = "_".join(f"{float(s):.3f}" for s in curve.get("shares", ()))
        n_shuf = int(curve.get("n_shuffles", 4000))
        curve_desc = f"empirical_ovr_{n_shuf}_shuffles_shares_{shares}"
    n_min = int(sub["n_children"].min()) if not sub.empty else 0
    n_max = int(sub["n_children"].max()) if not sub.empty else 0
    auc_max = float(sub["child_auc"].max()) if not sub.empty else float("nan")
    return {
        "panel": pid,
        "row_type": "cloud_summary",
        "target": target,
        "row_label": f"{int(sub['cohort'].nunique())} cohorts ({len(sub)} analyses)",
        "scope": "all_scopes",
        "scope_label": f"N={n_min}..{n_max}",
        "matched": "both",
        "highest_auc": auc_max,
        "above_chance": True,
        "n_analyses_kept": int(len(sub)),
        "counts_label": f"above={n_abv} ({pct_abv:.2f}%), below={n_bel} ({pct_bel:.2f}%)",
        "n_children_best": n_max,
        "n_above_upper_curve": n_abv,
        "pct_above_upper_curve": pct_abv,
        "n_below_lower_curve": n_bel,
        "pct_below_lower_curve": pct_bel,
        "n_inside_curves": n_in,
        "pct_inside_curves": pct_in,
        "chance_curve_used": curve_desc,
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
            target = str(pcfg["target"])
            kind = str(pcfg.get("kind", "descriptors"))
            if num_fmt == "cloud_summary" or pcfg.get("numbers_format") == "cloud_summary":
                ck = pcfg.get("null_curve_key")
                curve = None
                if ck is not None:
                    if str(ck) not in null_curves:
                        raise KeyError(f"Missing null curve {ck!r} in null_curves.")
                    curve = null_curves[str(ck)]
                rows.append(_cloud_summary_row(pid, target, kind, df, src, curve))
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
    for ref in config.get("outputs", {}).get("reference_clouds", ()):
        if "analysis_summaries" in tables:
            df = tables["analysis_summaries"]
            src = _format_source(paths["analysis_summaries"])
            ck = ref.get("null_curve_key")
            curve = None
            if ck is not None:
                if str(ck) not in null_curves:
                    raise KeyError(f"Missing null curve {ck!r} in null_curves.")
                curve = null_curves[str(ck)]
            rows.append(
                _cloud_summary_row(
                    str(ref["id"]),
                    str(ref["target"]),
                    str(ref.get("kind", "descriptors")),
                    df,
                    src,
                    curve,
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
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--derived-dir", type=Path, default=None)
    p.add_argument("--path", action="append", default=[], metavar="KEY=PATH")
    args = p.parse_args(argv)
    cfg_file = Path(args.config).expanduser().resolve()
    raw = load_yaml_config(cfg_file)
    base = cfg_file.parent
    derived_dir = Path(args.derived_dir).expanduser().resolve() if args.derived_dir else None
    raw_paths = dict(raw["paths"])
    for item in args.path:
        if "=" not in item:
            raise ValueError(f"Expected KEY=PATH for --path, got {item!r}.")
        k, v = item.split("=", 1)
        raw_paths[k] = None if v == "" else v
    out_raw = raw["outputs"]
    stem = str(out_raw["figure_stem"])
    if args.output_dir is not None:
        out_dir = Path(args.output_dir).expanduser().resolve()
        nums = out_raw.get("numbers_csv")
        nums_p = out_dir / (Path(str(nums)).name if nums else f"{stem}_numbers.csv")
    else:
        out_dir = _resolve(base, out_raw["output_dir"])
        nums = out_raw.get("numbers_csv")
        nums_p = _resolve(base, nums) if nums else out_dir / f"{stem}_numbers.csv"
    cfg = {
        "paths": {
            k: _resolve_path_or_list(base, v, derived_dir=derived_dir)
            for k, v in raw_paths.items()
            if v is not None
        },
        "figure": dict(raw["figure"]),
        "outputs": {
            "output_dir": out_dir,
            "figure_stem": stem,
            "numbers_csv": nums_p,
            "numbers_format": str(out_raw.get("numbers_format", "standard")),
            "reference_clouds": list(out_raw.get("reference_clouds", ())),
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


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-figure``."""
    main()


if __name__ == "__main__":
    cli()
