"""Render publication CSV tables and LaTeX row files from YAML configuration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.io import read_json, read_table

from eeg_adhd_epilepsy.analysis import cohort_summary as cs
from eeg_adhd_epilepsy.analysis import descriptor_catalog as dc
from eeg_adhd_epilepsy.analysis.decoding_summary import BALANCED_ACCURACY_COLS
from eeg_adhd_epilepsy.analysis.medication_contrast import (
    extract_normalisation_table,
    extract_transfer_table,
    load_medication_contrast_grid,
)
from eeg_adhd_epilepsy.io.report_paths import parse_report_cli
from eeg_adhd_epilepsy.utils.artifacts import write_table, write_text_atomic
from eeg_adhd_epilepsy.utils.formatting import format_interval, format_signed_diff, tex_escape
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config
from eeg_adhd_epilepsy.viz.decoding_style import CHANNELS_19

__all__ = (
    "build_cohort_characteristics_table build_decoding_table build_decoding_winners_table "
    "build_descriptor_catalog_table build_feature_attribution_table "
    "build_feature_sensitivity_table build_medication_contrast_table main"
).split()

_WIN_KEYS = (
    "winning_descriptors winning_descriptors_kind winning_level winning_cleaning "
    "winning_level_cleaning winning_kind winning_model"
).split()
_EMPTY_WIN = {**dict.fromkeys(_WIN_KEYS, "\u2013"), "winning_model_tex": "\u2013"}


def build_cohort_characteristics_table(
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Build cohort characteristics CSV DataFrame and LaTeX row fragments from YAML blocks."""
    paths = config["paths"]
    med = read_json(Path(paths["med_subgroups"])) if paths["med_subgroups"] is not None else None
    groups = cs.normalize_cohort_aggregates(read_json(Path(paths["cohort_aggregates"])), med)[
        "groups"
    ]
    blocks = list(config["blocks"])
    col_keys = [str(k) for b in blocks for k in b["columns"]]
    n_cols = {str(f): set(map(str, cols)) for f, cols in config["null_columns"].items()}
    denoms = {k: int(groups[k]["n_children"]) for k in col_keys}
    tex_lines: dict[str, list[str]] = {str(b["name"]): [] for b in blocks}
    csv_rows, order = [], 0

    for sp in config["rows"]:
        kind = str(sp["kind"])
        if kind in ("midrule", "header"):
            is_m = kind == "midrule"
            for b in blocks:
                tex_lines[str(b["name"])].append(
                    r"\midrule" if is_m else f"{sp['tex']}" + " &" * len(b["columns"]) + r" \\"
                )
            continue
        order += 1
        mtype = "median_range" if kind != "count" else ("n_pct" if sp["with_pct"] else "n")
        nulls = n_cols[str(sp["field"])] if kind == "count" and str(sp["field"]) in n_cols else ()
        cells: dict[str, tuple[str, int | str, str, str]] = {}
        for k in col_keys:
            if k in nulls:
                cells[k] = ("\u2013", "", "", "--")
                continue
            grp, denom = groups[k], denoms[k]
            if kind == "count":
                val = grp[sp["field"]]
                if val is None:
                    cells[k] = ("\u2013", "", "", "--")
                elif not sp["with_pct"]:
                    cells[k] = (f"{int(val):,}", int(val), "", f"{int(val):,}")
                else:
                    v, p = int(val), 100.0 * int(val) / denom
                    cells[k] = (f"{v:,} ({p:.1f}%)", v, f"{p:.1f}", f"{v:,} ({p:.1f}\\%)")
                continue
            is_age = kind == "age_range"
            pfx = "age" if is_age else "raw_recordings_per_child"
            m, lo, hi = (grp[f"{pfx}_{s}"] for s in ("median", "min", "max"))
            n_s = "" if m is None else f"{float(m):.{2 if is_age else 1}f}"
            r_s = "" if lo is None else (f"{lo:.2f}-{hi:.2f}" if is_age else f"{int(lo)}-{int(hi)}")
            if m is None or lo is None or hi is None or not np.isfinite(m):
                cd, td = "\u2013", "--"
            elif is_age:
                cd, td = f"{m:.1f} ({lo:.1f}\u2013{hi:.1f})", f"{m:.1f} ({lo:.1f}--{hi:.1f})"
            else:
                ms = f"{int(round(m))}" if abs(m - round(m)) < 1e-9 else f"{m:.1f}"
                cd, td = f"{ms} ({int(lo)}\u2013{int(hi)})", f"{ms} ({int(lo)}--{int(hi)})"
            cells[k] = (cd, n_s, r_s, td)
        vals = [cells[k][0] for k in col_keys]
        ext = [item for k in col_keys for item in (cells[k][1], cells[k][2])]
        csv_rows.append([order, sp["section"], sp["label"], mtype, *vals, *ext])
        for b in blocks:
            bcols = [str(k) for k in b["columns"]]
            tex_lines[str(b["name"])].append(
                f"{sp['tex']} & " + " & ".join(cells[k][3] for k in bcols) + r" \\"
            )

    counts = {
        **{f"n_{k}": f"{denoms[k]:,}" for k in col_keys},
        **{
            str(tk): f"{sum(denoms[str(m)] for m in ms):,}"
            for tk, ms in config["header_totals"].items()
        },
    }
    tex_parts: dict[str, str] = {}
    for b in blocks:
        name = str(b["name"])
        tex_parts[str(b["header_key"])] = str(b["header_rows"]).format(**counts).rstrip() + "\n"
        tex_parts[name] = "\n".join(tex_lines[name]) + "\n"
    sub_c = [x for k in col_keys for x in (f"{k}_n", f"{k}_pct")]
    cols = ["row_order", "section", "characteristic", "metric_type", *col_keys, *sub_c]
    return pd.DataFrame(csv_rows, columns=cols), tex_parts


def build_descriptor_catalog_table(config: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Build 46-descriptor CSV DataFrame and LaTeX tabular body."""
    paths = config["paths"]
    labels = load_yaml_config(Path(paths["labels"]))
    fits_p = Path(paths["fits_parquet"]) if paths["fits_parquet"] is not None else None
    cat_df = dc.build_descriptor_catalog(
        Path(paths["descriptors_yaml"]), fits_parquet=fits_p, catalog_cfg=config, labels=labels
    )
    if fits_p is None and paths["descriptor_catalog"] is not None:
        pre = read_table(Path(paths["descriptor_catalog"]), drop_all_empty=False)
        pre_c, cat_c = pre["code_name"].astype(str), cat_df["code_name"].astype(str)
        if pre_c.duplicated().any() or set(pre_c) != set(cat_c):
            raise ValueError("Precomputed descriptor_catalog code_name rows mismatch YAML catalog.")
        cat_df["level"] = cat_c.map(dict(zip(pre_c, pre["level"].astype(str), strict=True)))

    hdrs, lines, cur = cat_df.attrs["group_headers_tex"], [], None
    for _, r in cat_df.iterrows():
        sub = str(r["subfamily_code"])
        if sub != cur:
            if cur is not None:
                lines.append(r"\midrule")
            lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{{hdrs[sub]}}} \\\\")
            cur = sub
        lines.append(
            f"{r['tex_name']} & {r['tex_definition']} & {r['tex_parameters']} & {r['level']} \\\\"
        )
    return cat_df[list(dc.CSV_COLUMNS)].copy(), "\n".join(lines) + "\n"


def build_decoding_winners_table(config: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Build comparison winners CSV DataFrame and 12-column LaTeX tabular body."""
    paths = config["paths"]
    labels = load_yaml_config(Path(paths["labels"]))
    t_sc, ser_cfg = labels["table_scopes"], labels["series"]
    anas = [
        (
            str(a["series"]),
            bool(a["matched"]),
            str(a["kind"]),
            str(ser_cfg[str(a["series"])]["table_label"]),
        )
        for a in config["analyses"]
    ]
    ch = read_table(Path(paths["chance_summary"]), drop_all_empty=False)
    ch_all = ch.loc[ch["search_variant"].astype(str) == "all"].assign(
        matched=lambda d: d["matched"].astype(bool)
    )
    grouped_ch = {
        k: g
        for k, g in ch_all.groupby(["cohort", "target", "scope", "matched", "kind"], sort=False)
    }
    desc_m, sub_m = dc.load_descriptor_label_maps(
        descriptors_yaml=Path(paths["descriptors_yaml"]),
        catalog_cfg=load_yaml_config(Path(paths["descriptor_catalog_table"])),
        labels=labels,
    )

    pb_w, n_ana = float(config["parbox_width_mm"]), len(anas)
    win_tex_keys = ("winning_descriptors_kind", "winning_level_cleaning", "winning_model_tex")
    desc_w, desc_min = config["descriptor_wrap_width_mm"], config["descriptor_wrap_min_len"]
    sub_space_pt = float(config["subgroup_addlinespace_pt"])
    sections, rows, lines = list(config["sections"]), [], []

    for sec_idx, sec in enumerate(sections, start=1):
        sec_title, cnt_grps = str(sec["title"]), str(sec["count_groups"])
        tgt, scopes, sec_groups = str(sec["target"]), [str(s) for s in sec["scopes"]], sec["groups"]
        if config["show_section_headers"]:
            show_cnt = bool(config["show_count_groups_in_section_header"])
            tail = rf" \textit{{(Group 1 / 2: {tex_escape(cnt_grps)})}}" if show_cnt else ""
            hdr = rf"\multicolumn{{12}}{{@{{}}l}}{{\textbf{{{tex_escape(sec_title)}}}{tail}}} \\"
            if sec_idx > 1:
                lines.append(r"\addlinespace[1.4pt]")
            lines.extend([hdr, r"\addlinespace[1.1pt]"])
        n_pg = len(scopes) * n_ana
        for g_i, gs in enumerate(sec_groups):
            coh, i = str(gs["cohort"]), 0
            for sc in scopes:
                for ser, is_m, kind, a_lbl in anas:
                    ck = (coh, tgt, sc, is_m, kind)
                    hit = grouped_ch[ck]
                    if len(hit) != 1:
                        raise ValueError(f"Expected 1 chance_summary row for {ck}, got {len(hit)}.")
                    row = hit.iloc[0]
                    ba, blo, bhi, g1_c, g2_c = (float(row[c]) for c in BALANCED_ACCURACY_COLS)
                    is_meta = kind == "metadata"
                    if is_meta:
                        c95, pv, abv, wc, win = float("nan"), float("nan"), False, "", _EMPTY_WIN
                    else:
                        c95, pv = float(row["chance_p95"]), float(row["p_highest"])
                        if not (np.isfinite(c95) and np.isfinite(pv)):
                            raise ValueError(f"Non-finite chance_p95 or p_highest for {ck}.")
                        abv, wc = bool(row["above_chance"]), str(row["best_analysis"]).strip()
                        win = dc.parse_winning_analysis(wc, desc_m, sub_m, labels)
                    raw_sc = str(row["best_scope"]) if sc == "best" else sc
                    sc_lbl = str(t_sc[raw_sc])
                    n1, n2 = int(round(row["n_pos_best"])), int(round(row["n_neg_best"]))
                    n_ch = int(round(row["n_children_best"]))
                    auc = float(row["highest_auc"])
                    rows.append(
                        {
                            "section_order": sec_idx,
                            "section_title": sec_title,
                            "count_groups": cnt_grps,
                            "group_label": str(gs["label"]),
                            "cohort": coh,
                            "target": tgt,
                            "eye_state": sc_lbl,
                            "scope": raw_sc,
                            "analysis_label": a_lbl,
                            "series": ser,
                            "series_label": str(ser_cfg[ser]["figure_label"]),
                            "matched": is_m,
                            "n_group1": n1,
                            "n_group2": n2,
                            "n_children": n_ch,
                            "highest_auc": auc,
                            "chance_p95": c95,
                            "p_value": pv,
                            "above_chance": abv,
                            "bal_acc_pct": ba,
                            "bal_acc_ci95_lo": blo,
                            "bal_acc_ci95_hi": bhi,
                            "group1_correct_pct": g1_c,
                            "group2_correct_pct": g2_c,
                            **{k: win[k] for k in _WIN_KEYS},
                            "winning_model_short": win["winning_model_tex"],
                            "winning_analysis_code": wc,
                        }
                    )
                    sub_cell = ""
                    if i == 0:
                        tex_lbl = gs["tex_label"]
                        sub_cell = (
                            f"\\multirow[t]{{{n_pg}}}{{*}}[0pt]{{\\parbox[t]{{{pb_w:g}mm}}"
                            f"{{\\raggedright {tex_lbl}}}}}"
                            if tex_lbl is not None
                            else tex_escape(gs["label"])
                        )
                    ec = tex_escape(sc_lbl) if (sc == "best" or i % n_ana == 0) else ""
                    ba_c = format_interval(ba, blo, bhi, decimals=1) if np.isfinite(ba) else "--"
                    cl_c = f"{g1_c:.1f} / {g2_c:.1f}" if np.isfinite(ba) else "--"
                    t2 = ["--", "--"] if is_meta else [f"{c95:.3f}", f"{pv:.3f}"]
                    t3 = ["--"] * 3 if is_meta else [tex_escape(win[k]) for k in win_tex_keys]
                    if not is_meta and desc_w is not None:
                        desc_txt = win["winning_descriptors_kind"]
                        if len(desc_txt) > int(desc_min):
                            head, sep, tail = desc_txt.rpartition(" (")
                            body = f"{tex_escape(head)}\\\\({tex_escape(tail)}" if sep else t3[0]
                            t3[0] = f"\\parbox[t]{{{float(desc_w):.1f}mm}}{{\\raggedright {body}}}"
                    c_t = [sub_cell, ec, tex_escape(a_lbl), f"{n1} / {n2}", f"{auc:.3f}", *t2]
                    lines.append(" & ".join([*c_t, ba_c, cl_c, *t3]) + r" \\")
                    if len(scopes) > 1 and (i + 1) % n_ana == 0 and i < n_pg - 1:
                        lines.append(r"\addlinespace[0.8pt]")
                    i += 1
            if g_i < len(sec_groups) - 1:
                lines.append(
                    r"\midrule" if len(scopes) > 1 else f"\\addlinespace[{sub_space_pt:g}pt]"
                )
        if sec_idx < len(sections):
            lines.extend([r"\addlinespace[0.7pt]", r"\midrule"])
    return pd.DataFrame(rows), "\n".join(lines) + "\n"


def _row_iv(r: Mapping[str, Any], pfx: str = "auc", *, signed: bool = False) -> str:
    return format_interval(r[f"{pfx}_median"], r[f"{pfx}_lo95"], r[f"{pfx}_hi95"], signed=signed)


def build_medication_contrast_table(
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, str | dict[str, str]]:
    """Build YAML-driven medication contrast or transfer CSV and LaTeX row fragment(s)."""
    paths = config["paths"]
    labels = load_yaml_config(Path(paths["labels"]))
    ms, tb = labels["matching_schemes"], labels["transfer_blocks"]
    grid = load_medication_contrast_grid(Path(paths["medication_contrast"]))
    csv_frames: list[pd.DataFrame] = []
    tex_parts: dict[str, str] = {}

    for blk in config["blocks"]:
        specs, b_lines = [{"key": str(k), **ms[str(k)]} for k in blk["scheme_keys"]], []
        if str(blk["source"]) == "normalisation":
            df = extract_normalisation_table(grid, specs)
            for _, r in df.iterrows():
                cells = [
                    tex_escape(r["row_label"]),
                    _row_iv(r, "unmed_auc"),
                    _row_iv(r, "med_auc"),
                    _row_iv(r, "diff_unmed_minus_med", signed=True),
                    f"{float(r['share_unmed_higher_pct']):.1f}",
                ]
                b_lines.append(" & ".join(cells) + r" \\")
            csv_frames.append(df[list(blk["csv_columns"])].copy())
            return pd.concat(csv_frames, ignore_index=True), "\n".join(b_lines) + "\n"

        df_t = extract_transfer_table(
            grid, block_spec=tb[str(blk["transfer_block"])], schemes=specs
        )
        counts: dict[str, str] = {}
        for ckey in ("n_trained_adhd", "n_trained_non_adhd", "n_scored_transfer", "n_draws"):
            vals = df_t[ckey].astype(int).unique()
            if len(vals) != 1:
                raise ValueError(
                    f"Inconsistent {ckey!r} across schemes in {blk['block_name']}: {vals}."
                )
            counts[ckey] = f"{int(vals[0]):,}"
        idx = {(str(r["scheme_key"]), str(r["series_id"])): r for _, r in df_t.iterrows()}
        s_order, c_pfxs = list(blk["series_order"]), list(blk["csv_prefixes"])
        wrap_w, wrap_min, rows = blk["wrap_width_mm"], blk["wrap_min_len"], []
        stat_k = ("median", "lo95", "hi95")
        for ord_i, sp in enumerate(specs, start=1):
            sid, slbl = str(sp["key"]), str(sp["label"])
            hits = [idx[(sid, s)] for s in s_order]
            esc = tex_escape(slbl)
            s_tex = (
                f"\\parbox[t]{{{int(wrap_w)}mm}}{{\\raggedright {esc}}}"
                if wrap_w is not None and len(slbl) > int(wrap_min)
                else esc
            )
            b_lines.append(" & ".join([s_tex, *(_row_iv(h) for h in hits)]) + r" \\")
            h0 = hits[0]
            row: dict[str, Any] = {
                "block": str(blk["block_name"]),
                "scheme_order": ord_i,
                "scheme_key": sid,
                "matching_scheme": slbl,
                "n_trained_adhd": int(h0["n_trained_adhd"]),
                "n_trained_non_adhd": int(h0["n_trained_non_adhd"]),
                "n_scored_transfer": int(h0["n_scored_transfer"]),
                "n_draws": int(h0["n_draws"]),
            }
            for pfx in blk["all_csv_prefixes"]:
                row |= {f"{pfx}_{k}": float("nan") for k in stat_k}
            for pfx, h in zip(c_pfxs, hits, strict=True):
                row |= {f"{pfx}_{k}": float(h[f"auc_{k}"]) for k in stat_k}
            rows.append(row | {"source_file": str(h0["source_file"])})
        csv_frames.append(pd.DataFrame(rows))
        tkey = str(blk["transfer_block"])
        tex_parts[f"{tkey}_header"] = str(blk["header_rows"]).format(**counts).rstrip() + "\n"
        tex_parts[tkey] = "\n".join(b_lines) + "\n"

    return pd.concat(csv_frames, ignore_index=True), tex_parts


_PART1_PARBOX_MM, _S13_PARBOX_MM = 26.0, 27.0
_S13_VALUE_COLS = (
    "auc_1_45 auc_1_30 diff_1_30_minus_1_45 "
    "auc_all_windows auc_artefacts_removed diff_artefacts_minus_all_windows"
).split()


def _format_attribution_cell(record: pd.Series, scope_short: Mapping[str, str]) -> str:
    auc = float(record["highest_auc"])
    if not np.isfinite(auc):
        return "--"
    auc_tex = rf"\textbf{{{auc:.3f}}}" if bool(record["above_chance"]) else f"{auc:.3f}"
    scope = scope_short[str(record["best_scope"])]
    p95, p_val = float(record["chance_p95"]), float(record["p_highest"])
    return f"{auc_tex} ({scope}; {p95:.3f}, {p_val:.3f})"


def _format_group_cell(group: Mapping[str, Any], n_rows: int, width_mm: float) -> str:
    tex_label = group.get("tex_label")
    if tex_label is None:
        return tex_escape(group["label"])
    parbox = f"\\parbox[t]{{{width_mm:g}mm}}{{\\raggedright {tex_label}}}"
    return f"\\multirow[t]{{{n_rows}}}{{*}}[0pt]{{{parbox}}}"


def _load_catalog_maps(paths: Mapping[str, Any]) -> dict[str, Any]:
    labels = load_yaml_config(Path(paths["labels"]))
    catalog_cfg = load_yaml_config(Path(paths["descriptor_catalog_table"]))
    cat = dc.build_descriptor_catalog(
        Path(paths["descriptors_yaml"]), catalog_cfg=catalog_cfg, labels=labels
    )
    desc_map = dict(zip(cat["code_name"].astype(str), cat["winning_plain_name"].astype(str)))
    sub_map = dict(zip(cat["subfamily_code"].astype(str), cat["subfamily_label"].astype(str)))
    return {"labels": labels, "catalog": cat, "desc_map": desc_map, "sub_map": sub_map}


def _format_sensitivity_value(value: float, chance_p95: float | None = None) -> str:
    if not np.isfinite(value):
        return "--"
    if chance_p95 is None:
        return format_signed_diff(value, minus="$-$")
    is_above = np.isfinite(chance_p95) and value > chance_p95 + 1e-12
    return rf"\textbf{{{value:.3f}}}" if is_above else f"{value:.3f}"


def _top_picked_units(frame: pd.DataFrame, group_id: str) -> tuple[float, set[str]]:
    subset = frame.loc[frame["group_id"] == group_id]
    max_pct = float(subset["fold_presence_pct"].max())
    return max_pct, set(subset.loc[subset["fold_presence_pct"] >= max_pct - 1e-6, "unit_name"])


def _render_s12_winner_rows(
    part_id: str,
    frame: pd.DataFrame,
    group_tex: Sequence[str],
    count_tex: Sequence[str],
    shared: Mapping[str, Any],
) -> tuple[str, pd.DataFrame]:
    labels, desc_map, sub_map = shared["labels"], shared["desc_map"], shared["sub_map"]
    scope_short = labels["scope_short"]
    lines, win_labels, win_settings = [], [], []
    for idx, (_, record) in enumerate(frame.iterrows()):
        is_first = int(record["row_order"]) == 1
        if is_first and idx > 0:
            lines.append(r"\midrule")
        winner = dc.parse_winning_analysis(str(record["best_analysis"]), desc_map, sub_map, labels)
        win_label = winner["winning_descriptors"]
        setting = f"{winner['winning_level_cleaning']}; {winner['winning_model_tex']}"
        cells = [
            group_tex[idx] if is_first else "",
            tex_escape(record["unit_label"]),
            _format_attribution_cell(record, scope_short),
            count_tex[idx],
            tex_escape(win_label).replace("PCA ", "PCA~"),
            tex_escape(setting),
        ]
        lines.append(" & ".join(cells) + r" \\")
        win_labels.append(win_label)
        win_settings.append(setting)
    frame["part"] = part_id
    frame["winning_item_label"], frame["winning_setting_model"] = win_labels, win_settings
    return "\n".join(lines) + "\n", frame


def _table_s12_part1(
    config: Mapping[str, Any], shared: Mapping[str, Any]
) -> tuple[str, pd.DataFrame]:
    groups, kinds = list(config["part1_groups"]), list(config["part1_kinds"])
    keys = [(g["cohort"], g["target"], it["key"]) for g in groups for it in kinds]
    index = shared["tables"]["analysis_kind_chance"].set_index(
        ["cohort", "target", "analysis_kind"]
    )
    frame = index.reindex(keys).reset_index()
    frame["row_order"] = [i + 1 for _ in groups for i in range(len(kinds))]
    frame["group"] = [str(g["label"]) for g in groups for _ in kinds]
    frame["unit_code"] = [str(it["key"]) for _ in groups for it in kinds]
    frame["unit_label"] = [str(it["label"]) for _ in groups for it in kinds]
    group_tex = [_format_group_cell(g, len(kinds), _PART1_PARBOX_MM) for g in groups for _ in kinds]
    counts = [
        f"{round(float(r['n_analyses_best_scope'])):,} / "
        f"{round(float(r['n_analyses_kept_total'])):,} ({round(float(r['n_pos_best']))})"
        for _, r in frame.iterrows()
    ]
    return _render_s12_winner_rows("part1_kinds", frame, group_tex, counts, shared)


def _table_s12_part1b(
    config: Mapping[str, Any], shared: Mapping[str, Any]
) -> tuple[str, pd.DataFrame]:
    scopes, sets = [str(s) for s in config["part1b_scopes"]], list(config["part1b_sets"])
    keys = [(scope, it["key"]) for scope in scopes for it in sets]
    index = shared["tables"]["equal_footing_chance"].set_index(["scope", "equal_footing_set"])
    frame = index.reindex(keys).reset_index()
    frame["row_order"] = [i + 1 for _ in scopes for i in range(len(sets))]
    frame["group"] = "All children"
    frame["unit_code"] = [str(it["key"]) for _ in scopes for it in sets]
    frame["unit_label"] = [str(it["label"]) for _ in scopes for it in sets]
    group_tex = [tex_escape(shared["labels"]["table_scopes"][sc]) for sc in scopes for _ in sets]
    counts = [
        f"{round(float(r['n_analyses_kept'])):,} ({round(float(r['n_pos_best']))})"
        for _, r in frame.iterrows()
    ]
    return _render_s12_winner_rows(
        "part1b_spectral_vs_complexity", frame, group_tex, counts, shared
    )


def _render_s12_grid(
    part_id: str,
    groups: Sequence[Mapping[str, Any]],
    units: Sequence[tuple[str, str, str]],
    mode: str,
    shared: Mapping[str, Any],
    *,
    with_header: bool = False,
) -> tuple[str, str | None, pd.DataFrame]:
    brk, padding = r"\\", [""] * (5 - len(groups))
    header_tex = None
    if with_header:
        header_cells = [r"\textbf{Feature type}"]
        for g in groups:
            n_pos = round(float(shared["positive_counts"].loc[(g["cohort"], g["target"])]))
            h0, h1 = g["header_lines"]
            header_cells.append(rf"\shortstack[l]{{{h0}{brk}{h1}{brk}\textit{{({n_pos})}}}}")
        header_tex = " & ".join([*header_cells, *padding]) + r" \\" + "\n"
    keys = [(str(g["cohort"]), str(g["target"]), mode, str(c)) for c, _, _ in units for g in groups]
    frame = shared["unit_index"].reindex(keys).reset_index()
    scope_short = shared["labels"]["scope_short"]
    lines, prev_family = [], None
    for unit_idx, (_, plain_name, family) in enumerate(units):
        if family and family != prev_family:
            if prev_family is not None:
                lines.append(r"\addlinespace[1.5pt]")
            fam_row = rf"\multicolumn{{6}}{{@{{}}l@{{}}}}{{\textit{{{tex_escape(family)}}}}} \\"
            lines.extend([fam_row, r"\addlinespace[0.6pt]"])
            prev_family = family
        start = unit_idx * len(groups)
        cells = [
            _format_attribution_cell(frame.iloc[start + i], scope_short) for i in range(len(groups))
        ]
        lines.append(" & ".join([tex_escape(plain_name), *cells, *padding]) + r" \\")
    frame["part"] = part_id
    frame["row_order"] = [idx + 1 for idx in range(len(units)) for _ in groups]
    frame["group"] = [str(g["label"]) for _ in units for g in groups]
    frame["unit_code"] = [str(code) for code, _, _ in units for _ in groups]
    frame["unit_label"] = [str(name) for _, name, _ in units for _ in groups]
    return "\n".join(lines) + "\n", header_tex, frame


def _table_s12_part2(
    config: Mapping[str, Any], shared: Mapping[str, Any]
) -> tuple[dict[str, str], list[pd.DataFrame]]:
    cat = shared["catalog"]
    units = list(zip(cat["code_name"], cat["plain_name"], cat["family"], strict=True))
    tex_parts, csv_frames = {}, []
    for spec in config["part2_parts"]:
        key, hdr = str(spec["key"]), bool(spec["with_header"])
        rows_tex, hdr_tex, frame = _render_s12_grid(
            str(spec["id"]), config[f"{key}_groups"], units, "descriptor", shared, with_header=hdr
        )
        tex_parts[key] = rows_tex
        if hdr_tex is not None:
            tex_parts[f"{key}_header"] = hdr_tex
        csv_frames.append(frame)
    return tex_parts, csv_frames


def _table_s12_part3(
    config: Mapping[str, Any], shared: Mapping[str, Any]
) -> tuple[str, pd.DataFrame]:
    units = [(ch, ch, "") for ch in CHANNELS_19]
    rows_tex, _, frame = _render_s12_grid(
        "part3_electrodes", config["part3_groups"], units, "sensor", shared
    )
    return rows_tex, frame


def _table_s12_part4(
    config: Mapping[str, Any], shared: Mapping[str, Any]
) -> tuple[str, pd.DataFrame]:
    brk, tables = r"\\", shared["tables"]
    unit_index, sfs_index = shared["unit_index"], shared["sfs_index"]
    desc_map, scope_short = shared["desc_map"], shared["labels"]["scope_short"]
    lines, csv_rows = [], []
    for row_order, group in enumerate(config["part4_groups"], 1):
        gid, cohort, target, label = (
            group["group_id"],
            group["cohort"],
            group["target"],
            group["label"],
        )
        elec_recs = [(ch, unit_index.loc[(cohort, target, "sensor", ch)]) for ch in CHANNELS_19]
        best_ch, best_rec = max(elec_recs, key=lambda pair: float(pair[1]["highest_auc"]))
        n_above = sum(bool(rec["above_chance"]) for _, rec in elec_recs)
        sfs = sfs_index.loc[(cohort, target)]
        max_feat_pct, top_feat_codes = _top_picked_units(tables["sfs10_feature_freq"], gid)
        max_elec_pct, top_elec_codes = _top_picked_units(tables["sfs10_electrode_freq"], gid)
        top_features = sorted(desc_map[code] for code in top_feat_codes)
        top_electrodes = [ch for ch in CHANNELS_19 if ch in top_elec_codes]
        sfs_above, sfs_auc = bool(sfs["above_chance"]), float(sfs["highest_auc"])
        sfs_p95, sfs_p = float(sfs["chance_p95"]), float(sfs["p_highest"])
        sfs_auc_tex = rf"\textbf{{{sfs_auc:.3f}}}" if sfs_above else f"{sfs_auc:.3f}"
        feat_parts = [
            *(tex_escape(n) + "," for n in top_features[:-1]),
            rf"{tex_escape(top_features[-1])} ({round(max_feat_pct)}\%)",
        ]
        feat_cell = (
            rf"\shortstack[l]{{{brk.join(feat_parts)}}}" if len(top_features) > 1 else feat_parts[0]
        )
        elec_body = _format_attribution_cell(best_rec, scope_short).replace(" (", brk + "(")
        status = "above" if sfs_above else "at or below"
        row_cells = [
            tex_escape(label),
            rf"\shortstack[l]{{{tex_escape(best_ch)}: {elec_body}}}",
            f"{n_above} / 19",
            rf"\shortstack[l]{{{sfs_auc_tex} ({sfs_p95:.3f}, {sfs_p:.3f}){brk}{status}}}",
            feat_cell,
            rf"{tex_escape(', '.join(top_electrodes))} ({round(max_elec_pct)}\%)",
        ]
        lines.append(" & ".join(row_cells) + r" \\")
        csv_rows.append(
            {
                **best_rec.to_dict(),
                "part": "part4_s5_elec_and_selection",
                "row_order": row_order,
                "group": label,
                "best_electrode": best_ch,
                "electrodes_above_chance": n_above,
                "selection_model_auc": sfs_auc,
                "selection_model_chance_p95": sfs_p95,
                "selection_model_p_value": sfs_p,
                "selection_model_above_chance": sfs_above,
                "most_picked_feature_type": "; ".join(top_features),
                "most_picked_feature_pct": round(max_feat_pct, 2),
                "most_picked_electrode": ", ".join(top_electrodes),
                "most_picked_electrode_pct": round(max_elec_pct, 2),
            }
        )
    return "\n".join(lines) + "\n", pd.DataFrame(csv_rows)


def build_feature_attribution_table(
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Build Table S12 CSV and 11 rows-only LaTeX fragments."""
    paths = config["paths"]
    shared = _load_catalog_maps(paths)
    table_keys = [k for k in paths if k.endswith(("chance", "freq"))]
    tables = {k: read_table(Path(paths[k]), drop_all_empty=False) for k in table_keys}
    chance_df = read_table(Path(paths["chance_summary"]), drop_all_empty=False)
    query = "search_variant == 'all' and scope == 'best' and kind == 'descriptors' and matched"
    unit_cols = ["cohort", "target", "analysis_mode", "unit_name"]
    shared["tables"] = tables
    shared["unit_index"] = tables["unit_cross_scope_chance"].set_index(unit_cols)
    shared["sfs_index"] = tables["flat_sfs10_chance"].set_index(["cohort", "target"])
    shared["positive_counts"] = chance_df.query(query).set_index(["cohort", "target"])["n_pos_best"]

    p1_tex, p1_df = _table_s12_part1(config, shared)
    p1b_tex, p1b_df = _table_s12_part1b(config, shared)
    p2_tex, p2_dfs = _table_s12_part2(config, shared)
    p3_tex, p3_df = _table_s12_part3(config, shared)
    p4_tex, p4_df = _table_s12_part4(config, shared)
    tex_parts = {"part1": p1_tex, "part1b": p1b_tex, **p2_tex, "part3": p3_tex, "part4": p4_tex}
    return pd.concat([p1_df, p1b_df, *p2_dfs, p3_df, p4_df], ignore_index=True), tex_parts


def build_feature_sensitivity_table(
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Build Table S13 CSV (80 rows) and two rows-only LaTeX fragments."""
    paths, units = config["paths"], list(config["units"])
    desc_map = _load_catalog_maps(paths)["desc_map"]
    sens_df = read_table(Path(paths["sensitivity_summary"]), drop_all_empty=False)
    sens_index = sens_df.set_index(["cohort", "target", "analysis_mode", "unit_name"])
    unit_modes = [str(u["analysis_mode"]) for u in units]
    unit_names = [str(u["unit_name"]) for u in units]
    unit_labels = [
        desc_map[name] if mode == "descriptor" else f"Electrode {name}"
        for mode, name in zip(unit_modes, unit_names, strict=True)
    ]
    tex_parts, frames, group_order = {}, [], 0
    for fragment_key, groups in config["fragments"].items():
        keys = [
            (g["cohort"], g["target"], mode, name)
            for g in groups
            for mode, name in zip(unit_modes, unit_names, strict=True)
        ]
        frag_df = sens_index.reindex(keys).reset_index()
        lines, offset = [], 0
        for group_idx, group in enumerate(groups):
            group_order += 1
            if group_idx:
                lines.append(r"\midrule")
            group_tex = _format_group_cell(group, len(units), _S13_PARBOX_MM)
            for unit_idx, unit_label in enumerate(unit_labels):
                record = frag_df.iloc[offset]
                offset += 1
                p95 = float(record["chance_p95"])
                n_pos = str(round(float(record["cohort_max_n_pos"]))) if unit_idx == 0 else ""
                lead = [group_tex if unit_idx == 0 else "", n_pos, tex_escape(unit_label)]
                metrics = [
                    _format_sensitivity_value(float(record[c]), None if c[:5] == "diff_" else p95)
                    for c in _S13_VALUE_COLS
                ]
                metrics.append(f"{p95:.3f}" if np.isfinite(p95) else "--")
                end = r" \\" if unit_idx == len(units) - 1 else r" \\*"
                lines.append(" & ".join([*lead, *metrics]) + end)
                if unit_idx + 1 < len(units) and unit_modes[unit_idx + 1] != unit_modes[unit_idx]:
                    lines.append(r"\addlinespace[1.4pt]")
        tex_parts[fragment_key] = "\n".join(lines) + "\n"
        start_ord = group_order - len(groups) + 1
        frag_df["group_order"] = [start_ord + i for i in range(len(groups)) for _ in units]
        frag_df["unit_order"] = [i + 1 for _ in groups for i in range(len(units))]
        frag_df["unit_label"] = unit_labels * len(groups)
        frames.append(frag_df)
    return pd.concat(frames, ignore_index=True), tex_parts


_BUILDERS = {
    "cohort_characteristics": build_cohort_characteristics_table,
    "descriptor_catalog": build_descriptor_catalog_table,
    "decoding_winners": build_decoding_winners_table,
    "medication_contrast": build_medication_contrast_table,
    "feature_attribution_table": build_feature_attribution_table,
    "feature_sensitivity_table": build_feature_sensitivity_table,
}


def build_decoding_table(config: Mapping[str, Any]) -> tuple[Path, Path | dict[str, Path]]:
    """Build and write configured CSV and LaTeX row file(s)."""
    csv_df, tex_body = _BUILDERS[str(config["table_type"])](config)
    out = config["outputs"]
    csv_p, tex_p = write_table(csv_df, Path(out["csv_path"])), Path(out["tex_path"])
    if isinstance(tex_body, str):
        write_text_atomic(tex_p, tex_body)
        return csv_p, tex_p
    tex_paths: dict[str, Path] = {}
    for suffix, body in tex_body.items():
        part_p = tex_p.with_name(f"{tex_p.stem}_{suffix}{tex_p.suffix}")
        write_text_atomic(part_p, body)
        tex_paths[suffix] = part_p
    return csv_p, tex_paths


def main(argv: Sequence[str] | None = None) -> tuple[Path, Path | dict[str, Path]]:
    """CLI entry point registered as ``eeg-decoding-table``."""
    raw, _, paths, out_dir, _ = parse_report_cli(argv, "Render a CSV/LaTeX table.")
    stem = str(raw["outputs"]["table_stem"])
    out = {
        "output_dir": out_dir,
        "csv_path": out_dir / f"{stem}.csv",
        "tex_path": out_dir / f"{stem}.tex",
    }
    return build_decoding_table({**raw, "paths": paths, "outputs": out})


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-table``."""
    main()


if __name__ == "__main__":
    cli()
