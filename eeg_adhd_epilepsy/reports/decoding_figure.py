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
from eeg_adhd_epilepsy.viz.score_panel import (
    draw_interval_panel,
    draw_score_panel,
    resolve_score_panel_entries,
)
from eeg_adhd_epilepsy.viz.utils import save_fig
from eeg_adhd_epilepsy.viz.workflow_panel import draw_workflow_panel

__all__ = ["build_decoding_figure", "load_figure_tables", "main"]

_PANEL_TABLES = {
    "cohort": ("cohort_counts",),
    "workflow": ("schematic_counts",),
    "score": ("chance_summary",),
    "histograms": ("histogram_data",),
    "cloud": ("analysis_summaries", "chance_summary"),
    "interval": ("medication_contrast",),
}


def _interval_frame(pcfg: Mapping[str, Any], grid: Mapping[str, Any]) -> pd.DataFrame:
    if str(pcfg["interval_mode"]) == "difference":
        return extract_normalisation_table(grid, pcfg["schemes"])
    return extract_transfer_table(
        grid, block_spec=pcfg["transfer_block_spec"], schemes=pcfg["schemes"]
    )


_SCORE_META_COLS = (
    "panel subpanel scope scope_label row_label group_key series "
    "series_label matched kind counts_label source_file"
).split()
_CLOUD_COLS = (
    "panel row_type target kind n_cohorts n_analyses_kept n_dropped_rows n_children_min "
    "n_children_max highest_auc n_above_upper_curve pct_above_upper_curve "
    "n_below_lower_curve pct_below_lower_curve n_inside_curves pct_inside_curves "
    "chance_curve_used source_file"
).split()


def load_figure_tables(config: Mapping[str, Any]) -> dict[str, Any]:
    """Read each derived table required by ``config['panels']`` once via ``coco_pipe.io``."""
    panels, paths = config["panels"], config["paths"]
    needed = {n for p in panels for n in _PANEL_TABLES[str(p["type"])]}
    refs = config["outputs"]["reference_clouds"]
    if any(i.get("null_curve_key") for i in (*panels, *refs)) or "null_curves" in paths:
        needed.add("null_curves")
    labels = config.get("labels") or (
        load_yaml_config(Path(paths["labels"]))
        if ({"histogram_data", "medication_contrast"} & needed)
        else None
    )
    tables: dict[str, Any] = {}
    for name in sorted(needed):
        raw_path = paths[name]
        if name in ("analysis_summaries", "chance_summary"):
            frames = [read_table(Path(item), drop_all_empty=False) for item in raw_path]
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
            valid = None if labels is None else labels["matching_schemes"]
            tables[name] = load_medication_contrast_grid(Path(raw_path), valid_schemes=valid)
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
    return tables


def _build_figure_numbers(config: Mapping[str, Any], tables: Mapping[str, Any]) -> pd.DataFrame:
    paths, outputs = config["paths"], config["outputs"]
    num_fmt, max_dropped = str(outputs["numbers_format"]), int(outputs["max_dropped_rows"])
    null_curves, labels = tables.get("null_curves"), config.get("labels")
    rows: list[dict[str, Any]] = []
    cloud_specs: list[tuple[str, list[str], str, Any, tuple[str, ...], Any]] = []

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
            src = "; ".join(map(str, paths["chance_summary"]))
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
                            r |= {"chance_p95": np.nan, "p_highest": np.nan, "above_chance": False}
                        v0 = (pid, f"{pid}{c_i + 1}", sc, sc_lbl, str(spec["label"]), gk)
                        cnt_s = str(r["counts_label"]).strip().replace(" / ", "/")
                        v1 = (s_name, s_lbls[s_name], is_mat, kind, cnt_s, src)
                        rec = r | rt | dict(zip(_SCORE_META_COLS, (*v0, *v1), strict=True))
                        if bool(pcfg["show_scope_short"]):
                            rec["best_scope_short"] = str(pcfg["scope_short"][str(r["best_scope"])])
                        if pcfg["clamp_below_x"] is not None:
                            rec["clamped_below_05"] = bool(
                                float(r["highest_auc"]) < float(pcfg["clamp_below_x"]) - 1e-12
                            )
                        rows.append(rec)
        elif ptype == "interval":
            rows.extend(
                {"panel": pid, **ir.to_dict()}
                for _, ir in _interval_frame(pcfg, tables["medication_contrast"]).iterrows()
            )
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
            targets, kind = [str(t) for t in pcfg["targets"]], str(pcfg["kind"])
            if num_fmt == "cloud_summary":
                pfxs = tuple(str(p) for p in pcfg["cohort_prefixes"])
                cloud_specs.append(
                    (pid, targets, kind, pcfg["null_curve_key"], pfxs, pcfg["min_children"])
                )
            else:
                df = tables["analysis_summaries"]
                src = "; ".join(map(str, paths["analysis_summaries"]))
                sub = df.loc[df["target"].astype(str).isin(targets) & (df["kind"] == kind)]
                for pos in ("inside", "above", "below"):
                    cnt = int((sub["guessing_position"] == pos).sum())
                    pct = round(100.0 * cnt / len(sub), 4)
                    rows.append(
                        dict(
                            panel=pid,
                            metric=f"n_{pos}_guessing",
                            value=cnt,
                            pct=pct,
                            source_file=src,
                        )
                    )

    cloud_specs.extend(
        (
            str(ref["id"]),
            [str(t) for t in ref["targets"]],
            str(ref["kind"]),
            ref["null_curve_key"],
            tuple(str(p) for p in ref["cohort_prefixes"]),
            ref["min_children"],
        )
        for ref in outputs["reference_clouds"]
    )
    if cloud_specs:
        df, src = tables["analysis_summaries"], "; ".join(map(str, paths["analysis_summaries"]))
        for pid, targets, kind, ck, pfxs, min_c in cloud_specs:
            curve = null_curves[str(ck)] if ck is not None else None  # type: ignore[index]
            mask = df["target"].astype(str).isin(targets) & (df["kind"] == kind)
            if pfxs:
                mask &= df["cohort"].astype(str).str.startswith(pfxs)
            subset = df.loc[mask]
            valid = subset[["cohort", "n_children", "child_auc"]].notna().all(axis=1)
            if (n_drop := int((~valid).sum())) > max_dropped:
                raise ValueError(
                    f"Cloud summary {pid!r} dropped {n_drop} rows (max {max_dropped})."
                )
            sub = subset.loc[valid]
            n_lt = 0
            if min_c is not None:
                n_lt = int((sub["n_children"] < float(min_c)).sum())
                sub = sub.loc[sub["n_children"] >= float(min_c)]
            pos = classify_curve_position(
                sub["n_children"].to_numpy(float), sub["child_auc"].to_numpy(float), curve=curve
            )
            n_tot = len(sub)
            n_a, n_b, n_i = (int(np.sum(pos == k)) for k in ("above", "below", "inside"))
            p_a, p_b, p_i = (round(100.0 * c / n_tot, 4) for c in (n_a, n_b, n_i))
            tgt_lbl = targets[0] if len(targets) == 1 else ",".join(targets)
            c0 = (pid, "cloud_summary", tgt_lbl, kind, int(sub["cohort"].nunique()), n_tot, n_drop)
            c1 = (
                int(sub["n_children"].min()),
                int(sub["n_children"].max()),
                float(sub["child_auc"].max()),
            )
            ck_used = "analytic_binary" if curve is None else str(curve["kind"])
            c2 = (n_a, p_a, n_b, p_b, n_i, p_i, ck_used, src)
            rec = dict(zip(_CLOUD_COLS, (*c0, *c1, *c2), strict=True))
            if min_c is not None:
                rec["n_analyses_dropped_lt_min"] = n_lt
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
    tx = (float(pcfg["title_left"]) - l_x) / max(1e-6, r_x - l_x) if "title_left" in pcfg else 0.0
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
        peaks_arg = [by_id[str(k)] for k in pcfg["peaks_from_panel"]]
        draw_cloud_panel(
            fig.add_subplot(gs[0, 0]),
            pcfg,
            tables["analysis_summaries"],
            tables.get("chance_summary"),
            peaks_arg,
            title_x=tx,
            null_curves=tables.get("null_curves"),
        )
    elif ptype == "interval":
        draw_interval_panel(
            fig, gs[0, 0], pcfg, _interval_frame(pcfg, tables["medication_contrast"])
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
        if fcfg.get("bottom_legend") is not None:
            draw_bottom_legend(fig, fcfg["bottom_legend"], float(fcfg["width_mm"]))
        if fcfg.get("cloud_legend") is not None:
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
        if "scopes" in p:
            p["scopes"] = [
                (str(s), str(scope_labels[str(s)])) if isinstance(s, str) else tuple(s)
                for s in p["scopes"]
            ]
        if p["type"] == "score":
            p |= {
                "series_labels": series_labels,
                "legend_labels": labels["legend_labels"],
                "scope_short": labels["scope_short"],
            }
        elif p["type"] == "interval":
            p["schemes"] = [{"key": str(k), **match_schemes[str(k)]} for k in p["scheme_keys"]]
            if str(p["interval_mode"]) == "transfer":
                p["transfer_block_spec"] = labels["transfer_blocks"][str(p["transfer_block"])]
        panels.append(p)
    out_extra = dict(
        output_dir=out_dir,
        figure_stem=stem,
        numbers_csv=nums_p,
        reference_clouds=list(out_raw["reference_clouds"]),
    )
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
