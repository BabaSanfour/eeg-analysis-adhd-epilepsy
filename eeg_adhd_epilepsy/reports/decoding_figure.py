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
    histogram_percentages,
    select_cloud_rows,
)
from eeg_adhd_epilepsy.analysis.medication_contrast import (
    extract_normalisation_table,
    extract_transfer_table,
)
from eeg_adhd_epilepsy.io.decoding import load_medication_contrast_grid
from eeg_adhd_epilepsy.io.report_paths import parse_report_cli, resolve_report_path
from eeg_adhd_epilepsy.reports.descriptor_catalog import build_descriptor_catalog
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config
from eeg_adhd_epilepsy.viz.child_histograms_panel import draw_child_histograms_panel
from eeg_adhd_epilepsy.viz.cloud_panel import draw_cloud_panel
from eeg_adhd_epilepsy.viz.cohort_panel import draw_cohort_panel
from eeg_adhd_epilepsy.viz.decoding_style import MM_PER_INCH, SURFACE, pub_style
from eeg_adhd_epilepsy.viz.heatmap_panel import draw_correlation_panel, draw_heatmap_panel
from eeg_adhd_epilepsy.viz.panel_parts import draw_bottom_legend, draw_cloud_legend
from eeg_adhd_epilepsy.viz.score_panel import (
    draw_interval_panel,
    draw_paired_panel,
    draw_score_panel,
    resolve_score_panel_entries,
)
from eeg_adhd_epilepsy.viz.topomap_panel import draw_topomap_panel
from eeg_adhd_epilepsy.viz.utils import save_fig
from eeg_adhd_epilepsy.viz.workflow_panel import draw_workflow_panel

__all__ = ["build_decoding_figure", "load_figure_tables", "main"]


def load_figure_tables(config: Mapping[str, Any]) -> dict[str, Any]:
    """Read every derived table listed under ``config['paths']`` once and slice panel frames."""
    paths, labels = config["paths"], config["labels"]
    tables: dict[str, Any] = {}
    for name, raw_path in paths.items():
        if name in ("labels", "descriptors_yaml", "descriptor_catalog_table"):
            continue
        if isinstance(raw_path, list):
            df = pd.concat(
                [read_table(Path(item), drop_all_empty=False) for item in raw_path],
                ignore_index=True,
            )
            if "matched" in df.columns:
                df["matched"] = df["matched"].astype(bool)
            tables[name] = df
        elif name == "medication_contrast":
            tables[name] = load_medication_contrast_grid(Path(raw_path))
        elif name in ("cohort_counts", "schematic_counts", "null_curves"):
            p, raw = Path(raw_path), read_json(Path(raw_path))
            extra = (
                {"upset": pd.DataFrame(raw["upset"]), "source_file": str(p)}
                if name == "cohort_counts"
                else ({"source_file": str(p)} if name == "schematic_counts" else {})
            )
            tables[name] = {**raw, **extra} if extra else raw
        elif name == "histogram_data":
            p, h_out = Path(raw_path), {}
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
        else:
            tables[name] = read_table(Path(raw_path), drop_all_empty=False)

    plain_names, cat_order = None, None
    if "descriptors_yaml" in paths:
        cat = build_descriptor_catalog(
            Path(paths["descriptors_yaml"]),
            catalog_cfg=load_yaml_config(Path(paths["descriptor_catalog_table"])),
            labels=labels,
        )
        codes = cat["code_name"].astype(str)
        plain_names = dict(zip(codes, cat["plain_name"].astype(str), strict=True))
        cat_order = {code: idx for idx, code in enumerate(codes)}

    panel_data: dict[str, Any] = {}
    for pcfg in config["panels"]:
        pid, ptype = str(pcfg["id"]), str(pcfg["type"])
        if ptype == "interval":
            grid = tables["medication_contrast"]
            panel_data[pid] = (
                extract_normalisation_table(grid, pcfg["schemes"])
                if str(pcfg["interval_mode"]) == "difference"
                else extract_transfer_table(
                    grid, block_spec=pcfg["transfer_block_spec"], schemes=pcfg["schemes"]
                )
            )
        elif ptype == "paired":
            df = tables["sensitivity_summary"]
            sub = (
                df.loc[df["group_id"] == str(pcfg["group_id"])]
                .sort_values("row_order")
                .reset_index(drop=True)
            )
            if plain_names is not None:
                sub["display_label"] = [
                    plain_names[str(u)] if str(m) == "descriptor" else str(u)
                    for m, u in zip(sub["analysis_mode"], sub["unit_name"], strict=True)
                ]
            panel_data[pid] = sub
        elif ptype == "heatmap":
            src_df = tables[str(pcfg["source"])].copy()
            if plain_names is not None and cat_order is not None:
                src_df["plain_name"] = src_df["unit_name"].astype(str).map(plain_names)
                src_df = (
                    src_df.assign(_k=src_df["unit_name"].astype(str).map(cat_order))
                    .sort_values(
                        ["cohort", "target", "is_consistent", "_k"],
                        ascending=[True, True, False, True],
                    )
                    .drop(columns="_k")
                )
                src_df["row_order"] = src_df.groupby(["cohort", "target"], sort=False).cumcount()
            by_ct = {
                k: g.sort_values("row_order")
                for k, g in src_df.groupby(["cohort", "target"], sort=False)
            }
            panel_data[pid] = pd.concat(
                [by_ct[(str(g["cohort"]), str(g["target"]))] for g in pcfg["groups"]],
                ignore_index=True,
            )
        elif ptype == "correlation":
            order = [str(gid) for gid in pcfg["group_order"]]
            pairs = [(order[r], order[c]) for r in range(1, len(order)) for c in range(r)]
            panel_data[pid] = (
                tables[str(pcfg["source"])]
                .set_index(["group_1", "group_2"])
                .loc[pairs]
                .reset_index()
            )
        elif ptype == "topomap":
            by_cts = {
                k: g.sort_values("channel_order")
                for k, g in tables[str(pcfg["source"])].groupby(
                    ["cohort", "target", "scope"], sort=False
                )
            }
            panel_data[pid] = pd.concat(
                [
                    by_cts[(str(g["cohort"]), str(g["target"]), str(sc))]
                    for sc in pcfg["scopes"]
                    for g in pcfg["groups"]
                ],
                ignore_index=True,
            )
        elif ptype == "histograms":
            gkeys = [str(g["group_key"]) for g in pcfg["groups"]]
            panel_data[pid] = histogram_percentages(
                tables["histogram_data"], gkeys, n_bins=int(pcfg.get("n_bins", 12))
            )
        elif ptype == "cloud":
            panel_data[pid] = select_cloud_rows(
                tables["analysis_summaries"],
                query=str(pcfg["query"]),
                max_dropped_rows=int(pcfg["max_dropped_rows"]),
                label=f"Cloud panel {pid!r}",
            )
    tables["panel_data"] = panel_data
    return tables


def _build_figure_numbers(config: Mapping[str, Any], tables: Mapping[str, Any]) -> pd.DataFrame:
    paths, outputs = config["paths"], config["outputs"]
    num_fmt, max_dropped = str(outputs["numbers_format"]), int(outputs["max_dropped_rows"])
    labels = config["labels"]
    rows: list[dict[str, Any]] = []
    cloud_specs: list[tuple[str, str, Any]] = []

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
            src = str(paths["schematic_counts"])
            rows.extend(
                {"panel": pid, "metric": k, "value": v, "source_file": src}
                for k, v in tables["schematic_counts"].items()
                if k not in {"source_file", "coverage_fraction"}
            )
        elif ptype == "score":
            t_key = str(pcfg["table"]) if "table" in pcfg else "chance_summary"
            src = "; ".join(map(str, paths[t_key]))
            s_lbls = {k: str(v["figure_label"]) for k, v in labels["series"].items()}
            scopes, cells = resolve_score_panel_entries(pcfg, tables[t_key])
            rt = {"row_type": "score"} if num_fmt == "cloud_summary" else {}
            for r_i, spec in enumerate(pcfg["rows"]):
                gk = str(spec["group_key"])
                for c_i, (sc, sc_lbl) in enumerate(scopes):
                    for _, s_name, is_mat, kind, hit in cells[(r_i, sc)]:
                        r = hit.to_dict()
                        if kind != "descriptors":
                            r |= {"chance_p95": np.nan, "p_highest": np.nan, "above_chance": False}
                        rec = (
                            r
                            | rt
                            | {
                                "panel": pid,
                                "subpanel": f"{pid}{c_i + 1}",
                                "scope": sc,
                                "scope_label": sc_lbl,
                                "row_label": str(spec["label"]),
                                "group_key": gk,
                                "series": s_name,
                                "series_label": s_lbls[s_name],
                                "matched": is_mat,
                                "kind": kind,
                                "counts_label": str(r["counts_label"]).strip().replace(" / ", "/"),
                                "source_file": src,
                            }
                        )
                        if bool(pcfg["show_scope_short"]):
                            rec["best_scope_short"] = str(pcfg["scope_short"][str(r["best_scope"])])
                        if pcfg["clamp_below_x"] is not None:
                            rec["clamped_below_05"] = bool(
                                float(r["highest_auc"]) < float(pcfg["clamp_below_x"]) - 1e-12
                            )
                        rows.append(rec)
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
            query = str(pcfg["query"])
            if num_fmt == "cloud_summary":
                cloud_specs.append((pid, query, pcfg["null_curve_key"]))
            else:
                src = "; ".join(map(str, paths["analysis_summaries"]))
                sub, _ = tables["panel_data"][pid]
                for pos in ("inside", "above", "below"):
                    cnt = int((sub["chance_position"] == pos).sum())
                    pct = round(100.0 * cnt / len(sub), 4)
                    rows.append(
                        dict(
                            panel=pid,
                            metric=f"n_{pos}_chance_curve",
                            value=cnt,
                            pct=pct,
                            source_file=src,
                        )
                    )
        elif pid in tables["panel_data"]:
            rows.extend(
                {"panel": pid, **row} for row in tables["panel_data"][pid].to_dict("records")
            )

    if "reference_clouds" in outputs:
        cloud_specs.extend(
            (str(ref["id"]), str(ref["query"]), ref["null_curve_key"])
            for ref in outputs["reference_clouds"]
        )
    if cloud_specs:
        df, src = tables["analysis_summaries"], "; ".join(map(str, paths["analysis_summaries"]))
        for pid, query, ck in cloud_specs:
            curve = tables["null_curves"][str(ck)] if ck is not None else None
            sub, n_drop = (
                tables["panel_data"][pid]
                if pid in tables["panel_data"]
                else select_cloud_rows(
                    df,
                    query=query,
                    max_dropped_rows=max_dropped,
                    label=f"Cloud summary {pid!r}",
                )
            )
            pos = sub["chance_position"].to_numpy()
            n_tot = len(sub)
            n_a, n_b, n_i = (int(np.sum(pos == k)) for k in ("above", "below", "inside"))
            p_a, p_b, p_i = (round(100.0 * c / n_tot, 4) for c in (n_a, n_b, n_i))
            rec = {
                "panel": pid,
                "row_type": "cloud_summary",
                "target": ",".join(dict.fromkeys(sub["target"].astype(str))),
                "kind": str(sub["kind"].iat[0]),
                "n_cohorts": int(sub["cohort"].nunique()),
                "n_analyses_kept": n_tot,
                "n_dropped_rows": n_drop,
                "n_children_min": int(sub["n_children"].min()),
                "n_children_max": int(sub["n_children"].max()),
                "highest_auc": float(sub["child_auc"].max()),
                "n_above_upper_curve": n_a,
                "pct_above_upper_curve": p_a,
                "n_below_lower_curve": n_b,
                "pct_below_lower_curve": p_b,
                "n_inside_curves": n_i,
                "pct_inside_curves": p_i,
                "chance_curve_used": "analytic_binary" if curve is None else str(curve["kind"]),
                "source_file": src,
            }
            rows.append(rec)
    return pd.DataFrame(rows)


def _draw_panel(
    fig: Figure,
    pcfg: Mapping[str, Any],
    tables: Mapping[str, Any],
    by_id: Mapping[str, Mapping[str, Any]],
) -> None:
    l_x, r_x, t_y, b_y = (float(v) for v in pcfg["box"])
    gs = gridspec.GridSpec(1, 1, figure=fig, left=l_x, right=r_x, top=t_y, bottom=b_y)
    pid, ptype = str(pcfg["id"]), str(pcfg["type"])
    if ptype == "cohort":
        draw_cohort_panel(fig, gs[0, 0], pcfg, tables["cohort_counts"])
    elif ptype == "workflow":
        draw_workflow_panel(fig.add_subplot(gs[0, 0]), pcfg, tables["schematic_counts"])
    elif ptype == "interval":
        draw_interval_panel(fig, gs[0, 0], pcfg, tables["panel_data"][pid])
    elif ptype == "paired":
        draw_paired_panel(fig, gs[0, 0], pcfg, tables["panel_data"][pid])
    elif ptype == "heatmap":
        draw_heatmap_panel(fig, gs[0, 0], pcfg, tables["panel_data"][pid])
    elif ptype == "correlation":
        draw_correlation_panel(fig, gs[0, 0], pcfg, tables["panel_data"][pid])
    elif ptype == "topomap":
        draw_topomap_panel(fig, gs[0, 0], pcfg, tables["panel_data"][pid])
    elif ptype in ("score", "histograms", "cloud"):
        tx = (float(pcfg["title_left"]) - l_x) / max(1e-6, r_x - l_x)
        if ptype == "score":
            t_key = str(pcfg["table"]) if "table" in pcfg else "chance_summary"
            draw_score_panel(fig, gs[0, 0], pcfg, tables[t_key], title_x=tx)
        elif ptype == "histograms":
            bins, pcts = tables["panel_data"][pid]
            draw_child_histograms_panel(
                fig, gs[0, 0], pcfg, tables["histogram_data"], bins, pcts, title_x=tx
            )
        else:
            peaks_arg = [by_id[str(k)] for k in pcfg["peaks_from_panel"]]
            nc = tables["null_curves"] if pcfg["null_curve_key"] is not None else None
            draw_cloud_panel(
                fig.add_subplot(gs[0, 0]),
                pcfg,
                tables["panel_data"][pid][0],
                tables["chance_summary"],
                peaks_arg,
                title_x=tx,
                null_curves=nc,
            )
    else:
        raise ValueError(f"Unknown panel type: {ptype!r}")


def build_decoding_figure(
    config: Mapping[str, Any], tables: Mapping[str, Any]
) -> tuple[Path, Path, Path]:
    """Render every configured panel directly from ``tables`` and write the audit CSV."""
    fcfg, out = config["figure"], config["outputs"]
    figsize = (float(fcfg["width_mm"]) / MM_PER_INCH, float(fcfg["height_mm"]) / MM_PER_INCH)
    by_id = {str(p["id"]): p for p in config["panels"]}
    with pub_style(fcfg):
        fig = plt.figure(figsize=figsize, facecolor=SURFACE)
        for pcfg in config["panels"]:
            _draw_panel(fig, pcfg, tables, by_id)
        if "bottom_legend" in fcfg:
            draw_bottom_legend(fig, fcfg["bottom_legend"], float(fcfg["width_mm"]))
        if "cloud_legend" in fcfg:
            draw_cloud_legend(fig, fcfg["cloud_legend"])
        out_dir, stem = Path(out["output_dir"]), str(out["figure_stem"])
        pdf_p = save_fig(
            fig, out_dir / f"{stem}.pdf", dpi=int(fcfg["pdf_dpi"]), bbox_inches=None, close=False
        )
        png_p = save_fig(
            fig, out_dir / f"{stem}.png", dpi=int(fcfg["png_dpi"]), bbox_inches=None, close=True
        )
    nums = _build_figure_numbers(config, tables)
    csv_p = Path(out["numbers_csv"])
    cols = ["panel", *(c for c in nums.columns if c != "panel")]
    write_table(nums[cols], csv_p)
    return pdf_p, png_p, csv_p


def main(argv: Sequence[str] | None = None) -> tuple[Path, Path, Path]:
    """CLI entry point registered as ``eeg-decoding-figure``."""
    raw, cfg_file, paths, out_dir, has_out = parse_report_cli(argv, "Render a decoding figure.")
    labels = load_yaml_config(Path(paths["labels"]))
    scope_labels = labels["scopes"]
    series_labels = {k: str(v["figure_label"]) for k, v in labels["series"].items()}
    out_raw = dict(raw["outputs"])
    stem, raw_nums = str(out_raw["figure_stem"]), out_raw["numbers_csv"]
    if not raw_nums:
        nums_p = out_dir / f"{stem}_numbers.csv"
    else:
        nums_p = (
            out_dir / Path(str(raw_nums)).name
            if has_out
            else resolve_report_path(cfg_file.parent, raw_nums)
        )
    panels, match_schemes = [], labels["matching_schemes"]
    for raw_p in raw["panels"]:
        p = dict(raw_p)
        if p["type"] == "score":
            p |= {
                "scope_labels": {**scope_labels, **p["scope_label_overrides"]},
                "series_labels": series_labels,
                "legend_labels": labels["legend_labels"],
                "scope_short": labels["scope_short"],
            }
        elif p["type"] == "interval":
            p["schemes"] = [{"key": str(k), **match_schemes[str(k)]} for k in p["scheme_keys"]]
            if str(p["interval_mode"]) == "transfer":
                p["transfer_block_spec"] = labels["transfer_blocks"][str(p["transfer_block"])]
        panels.append(p)
    out_extra = dict(output_dir=out_dir, figure_stem=stem, numbers_csv=nums_p)
    cfg = dict(
        paths=dict(paths),
        labels=labels,
        figure=dict(raw["figure"]),
        outputs=out_raw | out_extra,
        panels=panels,
    )
    return build_decoding_figure(cfg, load_figure_tables(cfg))


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-figure``."""
    main()


if __name__ == "__main__":
    cli()
