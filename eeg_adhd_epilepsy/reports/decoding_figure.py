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
    classify_curve_position,
    classify_guessing_position,
)
from eeg_adhd_epilepsy.analysis.medication_contrast import (
    extract_normalisation_table,
    extract_transfer_table,
    load_medication_contrast_grid,
)
from eeg_adhd_epilepsy.io.report_paths import parse_report_cli, resolve_report_path
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config
from eeg_adhd_epilepsy.viz.child_histograms_panel import draw_child_histograms_panel
from eeg_adhd_epilepsy.viz.cloud_panel import draw_cloud_panel
from eeg_adhd_epilepsy.viz.cohort_panel import draw_cohort_panel
from eeg_adhd_epilepsy.viz.decoding_style import (
    MM_PER_INCH,
    SURFACE,
    draw_bottom_legend,
    draw_cloud_legend,
    pub_style,
)
from eeg_adhd_epilepsy.viz.forest_panel import (
    draw_difference_forest_panel,
    draw_transfer_forest_panel,
)
from eeg_adhd_epilepsy.viz.score_panel import draw_score_panel, resolve_score_panel_entries
from eeg_adhd_epilepsy.viz.utils import save_fig
from eeg_adhd_epilepsy.viz.workflow_panel import draw_workflow_panel

__all__ = ["build_decoding_figure", "load_figure_tables", "main"]

_PANEL_TABLES = {
    "cohort": ("cohort_counts",),
    "workflow": ("schematic_counts",),
    "score": ("chance_summary",),
    "histograms": ("histogram_data",),
    "cloud": ("analysis_summaries", "chance_summary"),
    "difference_forest": ("medication_contrast",),
    "transfer_forest": ("medication_contrast",),
}


def load_figure_tables(config: Mapping[str, Any]) -> dict[str, Any]:
    """Read each derived table required by ``config['panels']`` once via ``coco_pipe.io``."""
    panels, paths = config["panels"], config["paths"]
    needed = {n for p in panels for n in _PANEL_TABLES[str(p["type"])]}
    refs = (config.get("outputs") or {}).get("reference_clouds") or ()
    if any(i.get("null_curve_key") for i in (*panels, *refs)) or paths.get("null_curves"):
        needed.add("null_curves")
    labels = config.get("labels")
    if labels is None and "histogram_data" in needed:
        labels = load_yaml_config(Path(paths["labels"]))
    tables: dict[str, Any] = {}
    for name in sorted(needed):
        raw_path = paths[name]
        if name in ("analysis_summaries", "chance_summary"):
            items = [raw_path] if isinstance(raw_path, (Path, str)) else list(raw_path)
            frames = [read_table(Path(item), drop_all_empty=False) for item in items]
            df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
            if name == "analysis_summaries" and (
                "guessing_position" not in df or df["guessing_position"].isna().any()
            ):
                df["guessing_position"] = classify_guessing_position(
                    df["n_children"].to_numpy(float), df["child_auc"].to_numpy(float)
                )
            elif name == "chance_summary":
                df["matched"] = df["matched"].astype(bool)
            tables[name] = df
        elif name == "medication_contrast":
            tables[name] = load_medication_contrast_grid(Path(raw_path))
        elif name in ("cohort_counts", "schematic_counts", "null_curves"):
            p = Path(raw_path)
            raw = read_json(p)
            if name == "cohort_counts":
                tables[name] = {**raw, "upset": pd.DataFrame(raw["upset"]), "source_file": str(p)}
            elif name == "schematic_counts":
                tables[name] = {**raw, "source_file": str(p)}
            else:
                tables[name] = raw
        elif name == "histogram_data":
            p = Path(raw_path)
            h_out = {}
            for k, info in read_json(p).items():
                entry = {
                    **info,
                    "labels": np.asarray(info["labels"], int),
                    "scores": np.asarray(info["scores"], float),
                    "source_file": str(p),
                }
                if labels is not None:
                    sc_l = str(labels["scopes"][str(entry["scope"])])
                    m_l = str(
                        labels["histogram_matched"]["matched" if entry["matched"] else "unmatched"]
                    )
                    entry.update(scope_label=sc_l, matched_label=m_l, cell_label=f"{sc_l}, {m_l}")
                h_out[str(k)] = entry
            tables[name] = h_out
    return tables


def _build_figure_numbers(config: Mapping[str, Any], tables: Mapping[str, Any]) -> pd.DataFrame:
    paths, outputs = config["paths"], config["outputs"]
    num_fmt, max_dropped = str(outputs["numbers_format"]), int(outputs["max_dropped_rows"])
    null_curves, labels = tables.get("null_curves"), config.get("labels")
    rows: list[dict[str, Any]] = []
    cloud_specs: list[dict[str, Any]] = []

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
            raw_src = paths["chance_summary"]
            src = "; ".join(map(str, [raw_src] if isinstance(raw_src, (Path, str)) else raw_src))
            s_lbls = (
                {k: str(v["figure_label"]) for k, v in labels["series"].items()}
                if labels is not None
                else {k: str(v) for k, v in pcfg["series_labels"].items()}
            )
            scopes, cells = resolve_score_panel_entries(pcfg, tables["chance_summary"])
            rt = {"row_type": "score"} if num_fmt == "cloud_summary" else {}
            for r_i, spec in enumerate(pcfg["rows"]):
                gk = "" if spec.get("group_key") is None else str(spec["group_key"])
                for c_i, (sc, sc_lbl) in enumerate(scopes):
                    for _, s_name, is_mat, kind, hit in cells[(r_i, sc)]:
                        r = hit.to_dict()
                        if kind != "descriptors":
                            r |= {
                                "chance_p95": float("nan"),
                                "p_highest": float("nan"),
                                "above_chance": False,
                            }
                        r |= rt | {
                            "panel": pid,
                            "subpanel": f"{pid}{c_i + 1}",
                            "scope": sc,
                            "scope_label": sc_lbl,
                        }
                        r |= {
                            "row_label": str(spec["label"]),
                            "group_key": gk,
                            "series": s_name,
                            "series_label": s_lbls[s_name],
                        }
                        r |= {
                            "matched": is_mat,
                            "kind": kind,
                            "counts_label": str(r["counts_label"]).strip().replace(" / ", "/"),
                            "source_file": src,
                        }
                        if bool(pcfg.get("show_scope_short", False)):
                            bs = str(r["best_scope"])
                            r["best_scope_short"] = str(pcfg["scope_short"][bs])
                        if pcfg.get("clamp_below_x") is not None:
                            r["clamped_below_05"] = bool(
                                float(r["highest_auc"]) < float(pcfg["clamp_below_x"]) - 1e-12
                            )
                        rows.append(r)
        elif ptype == "difference_forest":
            norm_df = extract_normalisation_table(tables["medication_contrast"], pcfg["schemes"])
            for _, nr in norm_df.iterrows():
                rows.append({"panel": pid, **nr.to_dict()})
        elif ptype == "transfer_forest":
            tr_df = extract_transfer_table(
                tables["medication_contrast"],
                block=str(pcfg.get("transfer_block", "cross_drug")),
                schemes=pcfg["schemes"],
            )
            for _, tr in tr_df.iterrows():
                rows.append({"panel": pid, **tr.to_dict()})
        elif ptype == "histograms":
            h_map, src = tables["histogram_data"], str(paths["histogram_data"])
            for i, spec in enumerate(pcfg["groups"]):
                clean = {
                    k: v
                    for k, v in h_map[str(spec["group_key"])].items()
                    if k not in {"labels", "scores", "matched_label"}
                }
                rows.append(
                    {"panel": pid, "subpanel": f"{pid}{i + 1}", **clean, "source_file": src}
                )
        elif ptype == "cloud":
            targets = (
                [str(t) for t in pcfg["targets"]]
                if pcfg.get("targets") is not None
                else [str(pcfg["target"])]
            )
            kind = str(pcfg["kind"])
            if num_fmt == "cloud_summary" or pcfg.get("numbers_format") == "cloud_summary":
                cloud_specs.append(
                    {
                        "id": pid,
                        "targets": targets,
                        "kind": kind,
                        "null_curve_key": pcfg.get("null_curve_key"),
                        "cohort_prefixes": tuple(pcfg.get("cohort_prefixes") or ()),
                        "min_children": pcfg.get("min_children"),
                    }
                )
            else:
                df, src = tables["analysis_summaries"], str(paths["analysis_summaries"])
                sub = df.loc[df["target"].astype(str).isin(targets) & (df["kind"] == kind)]
                n_tot = len(sub)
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

    for ref in outputs.get("reference_clouds") or ():
        cloud_specs.append(
            {
                "id": str(ref["id"]),
                "targets": [str(ref["target"])],
                "kind": str(ref["kind"]),
                "null_curve_key": ref.get("null_curve_key"),
                "cohort_prefixes": (),
                "min_children": None,
            }
        )
    if cloud_specs:
        df, raw_src = tables["analysis_summaries"], paths["analysis_summaries"]
        src = "; ".join(map(str, [raw_src] if isinstance(raw_src, (Path, str)) else raw_src))
        for cs_spec in cloud_specs:
            pid, targets, kind, ck = (
                cs_spec["id"],
                cs_spec["targets"],
                cs_spec["kind"],
                cs_spec["null_curve_key"],
            )
            curve = null_curves[str(ck)] if ck is not None else None  # type: ignore[index]
            mask = df["target"].astype(str).isin(targets) & (df["kind"] == kind)
            if cs_spec["cohort_prefixes"]:
                mask &= df["cohort"].astype(str).str.startswith(cs_spec["cohort_prefixes"])
            subset = df.loc[mask]
            valid = subset[["cohort", "n_children", "child_auc"]].notna().all(axis=1)
            if (n_drop := int((~valid).sum())) > max_dropped:
                raise ValueError(
                    f"Cloud summary {pid!r} dropped {n_drop} rows (max {max_dropped})."
                )
            sub = subset.loc[valid]
            n_lt_min = 0
            if cs_spec["min_children"] is not None:
                min_c = float(cs_spec["min_children"])
                n_lt_min = int((sub["n_children"] < min_c).sum())
                sub = sub.loc[sub["n_children"] >= min_c]
            pos = classify_curve_position(
                sub["n_children"].to_numpy(float), sub["child_auc"].to_numpy(float), curve=curve
            )
            n_tot = len(sub)
            n_a, n_b, n_i = (int(np.sum(pos == k)) for k in ("above", "below", "inside"))
            p_a, p_b, p_i = (round(100.0 * c / n_tot, 4) for c in (n_a, n_b, n_i))
            tgt_lbl = targets[0] if len(targets) == 1 else ",".join(targets)
            cr: dict[str, Any] = {
                "panel": pid,
                "row_type": "cloud_summary",
                "target": tgt_lbl,
                "kind": kind,
            }
            cr |= {"n_cohorts": int(sub["cohort"].nunique()), "n_analyses_kept": n_tot}
            cr |= {"n_dropped_rows": n_drop, "n_children_min": int(sub["n_children"].min())}
            if cs_spec["min_children"] is not None:
                cr["n_analyses_dropped_lt_min"] = n_lt_min
            cr |= {
                "n_children_max": int(sub["n_children"].max()),
                "highest_auc": float(sub["child_auc"].max()),
            }
            cr |= {"n_above_upper_curve": n_a, "pct_above_upper_curve": p_a}
            cr |= {"n_below_lower_curve": n_b, "pct_below_lower_curve": p_b}
            cr |= {"n_inside_curves": n_i, "pct_inside_curves": p_i}
            cr |= {
                "chance_curve_used": "analytic_binary" if curve is None else str(curve["kind"]),
                "source_file": src,
            }
            rows.append(cr)
    return pd.DataFrame(rows)


def _draw_panel(
    fig: Figure,
    pcfg: Mapping[str, Any],
    tables: Mapping[str, Any],
    by_id: Mapping[str, Mapping[str, Any]],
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
        draw_score_panel(fig, gs[0, 0], pcfg, tables["chance_summary"], title_x=tx)
    elif ptype == "histograms":
        draw_child_histograms_panel(fig, gs[0, 0], pcfg, tables["histogram_data"], title_x=tx)
    elif ptype == "cloud":
        pk_ids = pcfg.get("peaks_from_panels")
        pk_id = pcfg.get("peaks_from_panel")
        peaks_arg: Any = (
            [by_id[str(k)] for k in pk_ids]
            if pk_ids is not None
            else (by_id[str(pk_id)] if pk_id is not None else None)
        )
        draw_cloud_panel(
            fig.add_subplot(gs[0, 0]),
            pcfg,
            tables["analysis_summaries"],
            tables.get("chance_summary"),
            peaks_arg,
            title_x=tx,
            null_curves=tables.get("null_curves"),
        )
    elif ptype == "difference_forest":
        norm_df = extract_normalisation_table(tables["medication_contrast"], pcfg["schemes"])
        draw_difference_forest_panel(fig, gs[0, 0], pcfg, norm_df)
    elif ptype == "transfer_forest":
        tr_df = extract_transfer_table(
            tables["medication_contrast"],
            block=str(pcfg.get("transfer_block", "cross_drug")),
            schemes=pcfg["schemes"],
        )
        draw_transfer_forest_panel(fig, gs[0, 0], pcfg, tr_df)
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
    pdf_dpi, png_dpi = int(fcfg["pdf_dpi"]), int(fcfg["png_dpi"])
    by_id = {str(p["id"]): p for p in config["panels"]}
    with pub_style(fcfg):
        fig = plt.figure(figsize=figsize, facecolor=SURFACE)
        for pcfg in config["panels"]:
            _draw_panel(fig, pcfg, tables, by_id)
        if fcfg.get("bottom_legend") is not None:
            draw_bottom_legend(fig, fcfg["bottom_legend"], float(fcfg["width_mm"]))
        if fcfg.get("cloud_legend") is not None:
            draw_cloud_legend(fig, fcfg["cloud_legend"])
        pdf_p, png_p = _save_pair(
            fig, out["output_dir"], out["figure_stem"], pdf_dpi=pdf_dpi, png_dpi=png_dpi
        )
    nums = _build_figure_numbers(config, tables)
    csv_p = Path(out["numbers_csv"])
    cols = (
        ["panel", *(c for c in nums.columns if c != "panel")]
        if "panel" in nums
        else list(nums.columns)
    )
    write_table(nums[cols], csv_p)
    return pdf_p, png_p, csv_p


def main(argv: Sequence[str] | None = None) -> tuple[Path, Path, Path]:
    """CLI entry point registered as ``eeg-decoding-figure``."""
    raw, cfg_file, paths, out_dir, has_out = parse_report_cli(argv, "Render a decoding figure.")
    labels = load_yaml_config(Path(paths["labels"]))
    scope_labels = labels["scopes"]
    series_labels = {k: str(v["figure_label"]) for k, v in labels["series"].items()}
    out_raw = dict(raw["outputs"])
    stem, raw_nums = str(out_raw["figure_stem"]), out_raw.get("numbers_csv")
    nums_p = (
        out_dir / Path(str(raw_nums)).name
        if raw_nums and has_out
        else (
            resolve_report_path(cfg_file.parent, raw_nums)
            if raw_nums
            else out_dir / f"{stem}_numbers.csv"
        )
    )
    panels = []
    match_schemes = labels.get("matching_schemes") or {}
    for raw_p in raw["panels"]:
        p = dict(raw_p)
        if "scopes" in p:
            p["scopes"] = [
                (str(s), str(scope_labels[str(s)])) if isinstance(s, str) else tuple(s)
                for s in p["scopes"]
            ]
        if p["type"] == "score":
            p |= {
                "series_labels": series_labels,
                "legend_labels": labels["legend_labels"],
                "scope_short": labels.get("scope_short", {}),
            }
        elif p["type"] in ("difference_forest", "transfer_forest") and "scheme_keys" in p:
            p["schemes"] = [{"key": str(k), **match_schemes[str(k)]} for k in p["scheme_keys"]]
        panels.append(p)
    outputs = out_raw | {
        "output_dir": out_dir,
        "figure_stem": stem,
        "numbers_csv": nums_p,
        "reference_clouds": list(out_raw.get("reference_clouds") or ()),
    }
    cfg = {
        "paths": dict(paths),
        "labels": labels,
        "figure": dict(raw["figure"]),
        "outputs": outputs,
        "panels": panels,
    }
    tables = load_figure_tables(cfg)
    return build_decoding_figure(cfg, tables)


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-figure``."""
    main()


if __name__ == "__main__":
    cli()
