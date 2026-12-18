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
from eeg_adhd_epilepsy.analysis.privacy import assert_no_identifiers
from eeg_adhd_epilepsy.io.report_paths import parse_report_cli, resolve_report_path
from eeg_adhd_epilepsy.reports._common import load_decoding_labels
from eeg_adhd_epilepsy.utils.artifacts import require_columns, require_key, write_table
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

_PANEL_TABLES = {
    "cohort": ("cohort_counts",),
    "workflow": ("schematic_counts",),
    "score": ("chance_summary",),
    "histograms": ("histogram_data",),
    "cloud": ("analysis_summaries", "chance_summary"),
}


def _read_table_or_list(raw: Path | str | Sequence[Path | str]) -> pd.DataFrame:
    items = [raw] if isinstance(raw, (Path, str)) else list(raw)
    if not items:
        raise ValueError("Expected at least one table path.")
    frames = [read_table(Path(item), drop_all_empty=False) for item in items]
    out = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    if out.empty:
        raise ValueError(f"Loaded empty table from {_format_source(items)}.")
    return out


def _format_source(raw: Path | str | Sequence[Path | str]) -> str:
    return "; ".join(str(x) for x in ([raw] if isinstance(raw, (Path, str)) else raw))


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _resolve_figure_config(
    raw: Mapping[str, Any],
    paths: Mapping[str, Any],
    out_dir: Path,
    base: Path,
    has_out: bool,
) -> dict[str, Any]:
    labels_path = Path(require_key(paths, "labels", "config[paths]"))
    labels = load_decoding_labels(labels_path)
    cohort_groups_cfg = require_key(labels, "cohort_groups", "decoding_labels")
    scope_labels = require_key(labels, "scopes", "decoding_labels")
    series_labels = {
        k: str(v["figure_label"])
        for k, v in require_key(labels, "series", "decoding_labels").items()
    }
    legend_labels = require_key(labels, "legend_labels", "decoding_labels")

    style_raw_path = paths.get("style")
    if style_raw_path is None:
        style_cfg: dict[str, Any] = {"figure": {}, "outputs": {}, "panel_defaults": {}}
    else:
        style_cfg = load_yaml_config(Path(style_raw_path))

    figure_cfg = _deep_merge(
        style_cfg.get("figure") or {}, require_key(raw, "figure", "figure_config")
    )
    bottom_legend = figure_cfg.get("bottom_legend")
    if bottom_legend is not None:
        leg = dict(bottom_legend)
        if "items" not in leg:
            leg["items"] = [
                {
                    "color": str(cohort_groups_cfg[str(gk)]["color"]),
                    "label": str(cohort_groups_cfg[str(gk)]["label"]),
                }
                for gk in require_key(leg, "group_keys", "bottom_legend")
            ] + [dict(it) for it in require_key(leg, "extra_items", "bottom_legend")]
        figure_cfg["bottom_legend"] = leg

    out_merged = _deep_merge(
        style_cfg.get("outputs") or {}, require_key(raw, "outputs", "figure_config")
    )
    stem = str(require_key(out_merged, "figure_stem", "outputs"))
    raw_nums = out_merged.get("numbers_csv")
    if has_out:
        nums_p = out_dir / (
            Path(str(raw_nums)).name if raw_nums is not None else f"{stem}_numbers.csv"
        )
    else:
        nums_p = (
            resolve_report_path(base, raw_nums)
            if raw_nums is not None
            else out_dir / f"{stem}_numbers.csv"
        )

    raw_write_fair = out_merged.get("write_fair_twin")
    write_fair = bool(raw_write_fair) if raw_write_fair is not None else False
    raw_refs = out_merged.get("reference_clouds")
    outputs = {
        **out_merged,
        "output_dir": out_dir,
        "figure_stem": stem,
        "numbers_csv": nums_p,
        "reference_clouds": list(raw_refs) if raw_refs is not None else [],
        "write_fair_twin": write_fair,
        "fair_twin_stem": (
            str(require_key(out_merged, "fair_twin_stem", "outputs")) if write_fair else None
        ),
    }

    panel_defaults = style_cfg.get("panel_defaults") or {}
    resolved_panels: list[dict[str, Any]] = []
    for raw_panel in require_key(raw, "panels", "figure_config"):
        ptype = str(require_key(raw_panel, "type", "panel"))
        panel = _deep_merge(panel_defaults.get(ptype) or {}, raw_panel)
        if ptype == "score":
            panel["scopes"] = [
                (str(s), str(scope_labels[str(s)])) if isinstance(s, str) else tuple(s)
                for s in require_key(panel, "scopes", "score_panel")
            ]
            if "rows" not in panel:
                target = str(require_key(panel, "target", "score_panel"))
                panel["rows"] = [
                    {
                        "label": str(cohort_groups_cfg[str(gk)]["hist_label"]),
                        "cohort": str(cohort_groups_cfg[str(gk)]["cohort"]),
                        "target": target,
                        "color": str(cohort_groups_cfg[str(gk)]["color"]),
                        "group_key": str(gk),
                    }
                    for gk in require_key(panel, "group_keys", "score_panel")
                ]
            panel["series_labels"] = series_labels
            panel["legend_labels"] = legend_labels
        elif ptype == "histograms":
            if "groups" not in panel:
                target = str(require_key(panel, "target", "histograms_panel"))
                panel["groups"] = [
                    {
                        "group_key": str(gk),
                        "label": str(cohort_groups_cfg[str(gk)]["hist_label"]),
                        "cohort": str(cohort_groups_cfg[str(gk)]["cohort"]),
                        "target": target,
                        "color": str(cohort_groups_cfg[str(gk)]["color"]),
                    }
                    for gk in require_key(panel, "group_keys", "histograms_panel")
                ]
        elif ptype == "cloud":
            if "cohort_groups" not in panel:
                panel["cohort_groups"] = {
                    str(cohort_groups_cfg[str(gk)]["code"]): {
                        "key": str(gk),
                        "label": str(cohort_groups_cfg[str(gk)]["label"]),
                        "color": str(cohort_groups_cfg[str(gk)]["color"]),
                    }
                    for gk in require_key(panel, "cohort_group_keys", "cloud_panel")
                }
            if "scopes" in panel:
                panel["scopes"] = [
                    (str(s), str(scope_labels[str(s)])) if isinstance(s, str) else tuple(s)
                    for s in panel["scopes"]
                ]
        resolved_panels.append(panel)

    return {
        "paths": dict(paths),
        "labels": labels,
        "figure": figure_cfg,
        "outputs": outputs,
        "panels": resolved_panels,
    }


def load_figure_tables(config: Mapping[str, Any]) -> dict[str, Any]:
    """Read every derived table required by ``config['panels']`` once via ``coco_pipe.io``."""
    panels = require_key(config, "panels", "figure_config")
    needed = {name for panel in panels for name in _PANEL_TABLES[str(panel["type"])]}
    paths = require_key(config, "paths", "figure_config")
    if paths.get("variant_chance_summary") is not None:
        needed.add("variant_chance_summary")

    raw_outputs = config.get("outputs") or {}
    refs = raw_outputs.get("reference_clouds") or ()
    req_curves = [
        str(item["null_curve_key"])
        for item in (*panels, *refs)
        if item.get("null_curve_key") is not None
    ]
    if req_curves or paths.get("null_curves") is not None:
        needed.add("null_curves")

    labels = config.get("labels")
    if labels is None and "histogram_data" in needed:
        labels = load_decoding_labels(Path(require_key(paths, "labels", "config[paths]")))
    tables: dict[str, Any] = {}
    for name in sorted(needed):
        raw_path = require_key(paths, name, "config[paths]")
        if raw_path is None:
            raise ValueError(f"Required table path {name!r} is None.")
        if name in ("analysis_summaries", "chance_summary", "variant_chance_summary"):
            df = _read_table_or_list(raw_path)
            if name == "analysis_summaries":
                require_columns(
                    df,
                    ("cohort", "target", "kind", "n_children", "child_auc"),
                    str(raw_path),
                )
                if "guessing_position" not in df or df["guessing_position"].isna().any():
                    df["guessing_position"] = classify_guessing_position(
                        df["n_children"].to_numpy(float), df["child_auc"].to_numpy(float)
                    )
            else:
                require_columns(
                    df,
                    (
                        "cohort",
                        "target",
                        "matched",
                        "scope",
                        "kind",
                        "search_variant",
                        "counts_label",
                        "highest_auc",
                        "chance_p95",
                        "above_chance",
                    ),
                    str(raw_path),
                )
                df["matched"] = df["matched"].astype(bool)
            key = "chance_summary" if name == "variant_chance_summary" else name
            tables[key] = pd.concat([tables[key], df], ignore_index=True) if key in tables else df
        elif name == "cohort_counts":
            p = Path(raw_path)
            raw_json = read_json(p)
            upset = pd.DataFrame(require_key(raw_json, "upset", str(p)))
            if upset.empty:
                raise ValueError(f"cohort_counts upset table in {p} is empty.")
            assert_no_identifiers(upset.columns, str(p))
            tables[name] = {**raw_json, "upset": upset, "source_file": str(p)}
        elif name == "histogram_data":
            p = Path(raw_path)
            raw_hist = read_json(p)
            if not raw_hist:
                raise ValueError(f"histogram_data in {p} is empty.")
            h_out: dict[str, Any] = {}
            for k, info in raw_hist.items():
                assert_no_identifiers(list(info), str(p))
                entry = {
                    **info,
                    "labels": np.asarray(info["labels"], int),
                    "scores": np.asarray(info["scores"], float),
                    "source_file": str(p),
                }
                if labels is not None:
                    scope_lbl = str(labels["scopes"][str(entry["scope"])])
                    matched_lbl = str(
                        labels["histogram_matched"]["matched" if entry["matched"] else "unmatched"]
                    )
                    entry["scope_label"] = scope_lbl
                    entry["matched_label"] = matched_lbl
                    entry["cell_label"] = f"{scope_lbl}, {matched_lbl}"
                h_out[str(k)] = entry
            tables[name] = h_out
        elif name == "schematic_counts":
            p = Path(raw_path)
            raw_sch = read_json(p)
            if not raw_sch:
                raise ValueError(f"schematic_counts in {p} is empty.")
            tables[name] = {**raw_sch, "source_file": str(p)}
        elif name == "null_curves":
            p = Path(raw_path)
            tables[name] = read_json(p)

    if missing := [k for k in req_curves if k not in tables.get("null_curves", {})]:
        raise KeyError(f"Missing required null_curves entries: {missing}.")
    return tables


def _score_numbers(
    pcfg: Mapping[str, Any],
    chance_df: pd.DataFrame,
    src: str,
    *,
    labels: Mapping[str, Any] | None = None,
    row_type: str | None = None,
) -> list[dict[str, Any]]:
    pid = str(pcfg["id"])
    if labels is not None:
        series_labels = {k: str(v["figure_label"]) for k, v in labels["series"].items()}
    else:
        series_labels = {
            k: str(v) for k, v in require_key(pcfg, "series_labels", "score_panel").items()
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
                raw_cnt = r["counts_label"]
                if raw_cnt is None or pd.isna(raw_cnt) or not str(raw_cnt).strip():
                    raise ValueError(
                        "chance_summary row is missing required non-empty 'counts_label'."
                    )
                cnt = str(raw_cnt).strip().replace(" / ", "/")
                raw_gk = spec.get("group_key")
                r.update(
                    **({"row_type": row_type} if row_type is not None else {}),
                    panel=pid,
                    subpanel=f"{pid}{c_i + 1}",
                    scope=sc,
                    scope_label=sc_lbl,
                    row_label=str(spec["label"]),
                    group_key="" if raw_gk is None else str(raw_gk),
                    series=s_name,
                    series_label=series_labels[s_name],
                    matched=is_mat,
                    kind=kind,
                    counts_label=cnt,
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
    *,
    max_dropped_rows: int,
) -> dict[str, Any]:
    subset = df.loc[(df["target"] == target) & (df["kind"] == kind)]
    valid_mask = subset[["cohort", "n_children", "child_auc"]].notna().all(axis=1)
    n_dropped = int((~valid_mask).sum())
    if n_dropped > max_dropped_rows:
        raise ValueError(
            f"Cloud summary {pid!r} ({target}, {kind}) dropped {n_dropped} rows "
            f"(max {max_dropped_rows})."
        )
    sub = subset.loc[valid_mask]
    if sub.empty:
        raise ValueError(
            f"Cloud summary {pid!r} has zero rows for target={target!r}, kind={kind!r}."
        )

    pos = classify_curve_position(
        sub["n_children"].to_numpy(float), sub["child_auc"].to_numpy(float), curve=curve
    )
    n_tot = len(sub)
    n_a, n_b, n_i = (int(np.sum(pos == k)) for k in ("above", "below", "inside"))
    p_a, p_b, p_i = (round(100.0 * c / n_tot, 4) for c in (n_a, n_b, n_i))
    curve_code = (
        "analytic_binary" if curve is None else str(require_key(curve, "kind", "null_curve"))
    )
    return {
        "panel": pid,
        "row_type": "cloud_summary",
        "target": target,
        "kind": kind,
        "n_cohorts": int(sub["cohort"].nunique()),
        "n_analyses_kept": n_tot,
        "n_dropped_rows": n_dropped,
        "n_children_min": int(sub["n_children"].min()),
        "n_children_max": int(sub["n_children"].max()),
        "highest_auc": float(sub["child_auc"].max()),
        "n_above_upper_curve": n_a,
        "pct_above_upper_curve": p_a,
        "n_below_lower_curve": n_b,
        "pct_below_lower_curve": p_b,
        "n_inside_curves": n_i,
        "pct_inside_curves": p_i,
        "chance_curve_used": curve_code,
        "source_file": src,
    }


def _build_figure_numbers(config: Mapping[str, Any], tables: Mapping[str, Any]) -> pd.DataFrame:
    paths = config["paths"]
    outputs = config["outputs"]
    num_fmt = str(require_key(outputs, "numbers_format", "outputs"))
    max_dropped_rows = int(require_key(outputs, "max_dropped_rows", "outputs"))
    null_curves = tables.get("null_curves")
    labels = config.get("labels")
    rows: list[dict[str, Any]] = []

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
                    labels=labels,
                    row_type="score" if num_fmt == "cloud_summary" else None,
                )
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
            df = tables["analysis_summaries"]
            src = _format_source(paths["analysis_summaries"])
            target = str(require_key(pcfg, "target", "cloud_panel"))
            kind = str(require_key(pcfg, "kind", "cloud_panel"))
            panel_fmt = pcfg.get("numbers_format")
            if num_fmt == "cloud_summary" or panel_fmt == "cloud_summary":
                ck = pcfg.get("null_curve_key")
                curve = (
                    null_curves[str(ck)] if (ck is not None and null_curves is not None) else None
                )
                rows.append(
                    _cloud_summary_row(
                        pid, target, kind, df, src, curve, max_dropped_rows=max_dropped_rows
                    )
                )
            else:
                sub = df.loc[(df["target"] == target) & (df["kind"] == kind)]
                if sub.empty:
                    raise ValueError(f"Cloud panel {pid!r} has zero rows for {target!r}, {kind!r}.")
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

    ref_clouds = outputs.get("reference_clouds")
    if ref_clouds:
        df = require_key(tables, "analysis_summaries", "tables")
        src = _format_source(paths["analysis_summaries"])
        for ref in ref_clouds:
            ck = ref.get("null_curve_key")
            curve = null_curves[str(ck)] if (ck is not None and null_curves is not None) else None
            rows.append(
                _cloud_summary_row(
                    str(require_key(ref, "id", "reference_cloud")),
                    str(require_key(ref, "target", "reference_cloud")),
                    str(require_key(ref, "kind", "reference_cloud")),
                    df,
                    src,
                    curve,
                    max_dropped_rows=max_dropped_rows,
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
        pk_id = pcfg.get("peaks_from_panel")
        pk_cfg = by_id[str(pk_id)] if pk_id is not None else None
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
    pdf_dpi: int,
    png_dpi: int,
) -> tuple[Path, Path]:
    pdf_p = save_fig(fig, out_dir / f"{stem}.pdf", dpi=pdf_dpi, bbox_inches=None, close=False)
    png_p = save_fig(fig, out_dir / f"{stem}.png", dpi=png_dpi, bbox_inches=None, close=True)
    return pdf_p, png_p


def build_decoding_figure(
    config: Mapping[str, Any], tables: Mapping[str, Any]
) -> tuple[Path, Path, Path]:
    """Render every configured panel directly from ``tables`` and write the audit CSV."""
    fcfg = require_key(config, "figure", "figure_config")
    out = require_key(config, "outputs", "figure_config")
    figsize = (float(fcfg["width_mm"]) / MM_PER_INCH, float(fcfg["height_mm"]) / MM_PER_INCH)
    pdf_dpi = int(require_key(fcfg, "pdf_dpi", "figure"))
    png_dpi = int(require_key(fcfg, "png_dpi", "figure"))
    by_id = {str(p["id"]): p for p in config["panels"]}
    with pub_style(fcfg):
        fig = plt.figure(figsize=figsize, facecolor=SURFACE)
        for pcfg in config["panels"]:
            _draw_panel(fig, pcfg, tables, by_id)
        leg_cfg = fcfg.get("bottom_legend")
        if leg_cfg is not None:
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
    if not panels:
        raise ValueError("build_fair_score_figure requires at least one score panel.")
    fcfg = require_key(config, "figure", "figure_config")
    w_in = float(fcfg["width_mm"]) / MM_PER_INCH
    h_in = max(86.0, 26.0 + 12.0 * sum(len(p["rows"]) for p in panels)) / MM_PER_INCH
    pdf_dpi = int(require_key(fcfg, "pdf_dpi", "figure"))
    png_dpi = int(require_key(fcfg, "png_dpi", "figure"))
    out = require_key(config, "outputs", "figure_config")
    fair_stem = str(require_key(out, "fair_twin_stem", "outputs"))
    with pub_style(fcfg):
        fig = plt.figure(figsize=(w_in, h_in), facecolor=SURFACE)
        n = len(panels)
        span = (0.90 - 0.12 - 0.08 * (n - 1)) / n
        for i, pcfg in enumerate(panels):
            top = 0.90 - i * (span + 0.08)
            box = [float(pcfg["box"][0]), float(pcfg["box"][1]), top, top - span]
            _draw_panel(fig, {**pcfg, "box": box}, tables, {}, show_fair=True)
        return _save_pair(fig, out["output_dir"], fair_stem, pdf_dpi=pdf_dpi, png_dpi=png_dpi)


def main(argv: Sequence[str] | None = None) -> tuple[Path, Path, Path]:
    """CLI entry point registered as ``eeg-decoding-figure``."""
    raw, cfg_file, paths, out_dir, has_out = parse_report_cli(argv, "Render a decoding figure.")
    cfg = _resolve_figure_config(raw, paths, out_dir, cfg_file.parent, has_out)
    tables = load_figure_tables(cfg)
    res = build_decoding_figure(cfg, tables)
    if cfg["outputs"]["write_fair_twin"]:
        build_fair_score_figure(cfg, tables)
    return res


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-figure``."""
    main()


if __name__ == "__main__":
    cli()
