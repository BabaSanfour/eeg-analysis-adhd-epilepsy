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
from eeg_adhd_epilepsy.utils.formatting import format_interval, tex_escape
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = (
    "build_cohort_characteristics_table build_decoding_table build_decoding_winners_table "
    "build_descriptor_catalog_table build_medication_contrast_table "
    "build_stratified_cohort_characteristics_table main"
).split()

_UPPER = (*cs.STIMULANT_SUBGROUPS, *cs.ANALYSED_GROUPS, "analysed")
_LOWER = (*cs.EXCLUDED_GROUPS, "excluded", "all")
_WIN_KEYS = (
    "winning_descriptors winning_descriptors_kind winning_level winning_cleaning "
    "winning_level_cleaning winning_kind winning_model"
).split()
_EMPTY_WIN = {**dict.fromkeys(_WIN_KEYS, "\u2013"), "winning_model_tex": "\u2013"}


def _render_cohort_blocks(
    rows_cfg: Sequence[Mapping[str, Any]],
    groups: Mapping[str, Mapping[str, Any]],
    col_keys: Sequence[str],
    block_cols: Mapping[str, Sequence[str]],
    *,
    null_columns: Mapping[str, set[str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, str], dict[str, int]]:
    n_cols, denoms = null_columns or {}, {k: int(groups[k]["n_children"]) for k in col_keys}
    blocks: dict[str, list[str]] = {name: [] for name in block_cols}
    csv_rows, order = [], 0
    for sp in rows_cfg:
        kind = str(sp["kind"])
        if kind in ("midrule", "header"):
            is_m = kind == "midrule"
            for name, bcols in block_cols.items():
                blocks[name].append(
                    r"\midrule" if is_m else f"{sp['tex']}" + " &" * len(bcols) + r" \\"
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
        for name, bcols in block_cols.items():
            blocks[name].append(f"{sp['tex']} & " + " & ".join(cells[k][3] for k in bcols) + r" \\")
    sub_c = [x for k in col_keys for x in (f"{k}_n", f"{k}_pct")]
    cols = ["row_order", "section", "characteristic", "metric_type", *col_keys, *sub_c]
    return (
        pd.DataFrame(csv_rows, columns=cols),
        {k: "\n".join(v) + "\n" for k, v in blocks.items()},
        denoms,
    )


def build_cohort_characteristics_table(
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Build all-children cohort characteristics CSV DataFrame and LaTeX row fragments."""
    paths = config["paths"]
    med = read_json(Path(paths["med_subgroups"])) if paths["med_subgroups"] is not None else None
    groups = cs.normalize_cohort_aggregates(read_json(Path(paths["cohort_aggregates"])), med)[
        "groups"
    ]
    df, blocks, denoms = _render_cohort_blocks(
        config["rows"], groups, cs.ALL_GROUPS, {"analysed": _UPPER, "excluded": _LOWER}
    )
    c_keys = (
        ("n_analysed", "analysed"),
        ("n_stimulant", "adhd_stimulant"),
        ("n_excluded", "excluded"),
    )
    counts = {k: f"{denoms[g]:,}" for k, g in c_keys}
    hdrs = config["header_rows"]
    return df, {
        "analysed_header": str(hdrs["analysed"]).format(**counts).rstrip() + "\n",
        "analysed": blocks["analysed"],
        "excluded_header": str(hdrs["excluded"]).format(**counts).rstrip() + "\n",
        "excluded": blocks["excluded"],
    }


def build_stratified_cohort_characteristics_table(
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Build stratified cohort characteristics CSV and LaTeX fragments (e.g. by sex or age)."""
    groups = read_json(Path(config["paths"]["cohort_aggregates"]))[str(config["stratified_key"])]
    col_keys = [str(k) for k in config["column_groups"]]
    nulls = {str(f): {str(c) for c in cols} for f, cols in config["null_columns"].items()}
    df, blocks, denoms = _render_cohort_blocks(
        config["rows"], groups, col_keys, {"rows": col_keys}, null_columns=nulls
    )
    counts = {f"n_{k}": f"{denoms[k]:,}" for k in col_keys}
    counts["n_total"] = f"{sum(denoms.values()):,}"
    for tk, ms in config["header_totals"].items():
        counts[str(tk)] = f"{sum(denoms[str(m)] for m in ms):,}"
    hdr = str(config["header_rows"]).format(**counts).rstrip() + "\n"
    return df, {"header": hdr, "rows": blocks["rows"]}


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
    show_sec_hdrs = bool(config["show_section_headers"])
    show_cnt_grps = bool(config["show_count_groups_in_section_header"])
    desc_wrap_w, desc_wrap_min = (
        config["descriptor_wrap_width_mm"],
        config["descriptor_wrap_min_len"],
    )
    sub_space_pt = float(config["subgroup_addlinespace_pt"])
    sections, rows, lines = list(config["sections"]), [], []

    for sec_idx, sec in enumerate(sections, start=1):
        sec_title, cnt_grps = str(sec["title"]), str(sec["count_groups"])
        tgt, scopes, sec_groups = str(sec["target"]), [str(s) for s in sec["scopes"]], sec["groups"]
        if show_sec_hdrs:
            hdr_tail = (
                r" \textit{(Group 1 / 2: " + tex_escape(cnt_grps) + r")}" if show_cnt_grps else ""
            )
            hdr = (
                r"\multicolumn{12}{@{}l}{\textbf{"
                + tex_escape(sec_title)
                + r"}"
                + hdr_tail
                + r"} \\"
            )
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
                    if is_meta:
                        t3 = ["--"] * 3
                    else:
                        d_txt = win["winning_descriptors_kind"]
                        d_tex = tex_escape(d_txt)
                        if desc_wrap_w is not None and len(d_txt) > int(desc_wrap_min):
                            head, sep, tail = d_txt.rpartition(" (")
                            body = f"{tex_escape(head)}\\\\({tex_escape(tail)}" if sep else d_tex
                            d_tex = (
                                f"\\parbox[t]{{{float(desc_wrap_w):.1f}mm}}{{\\raggedright {body}}}"
                            )
                        t3 = [
                            d_tex,
                            tex_escape(win["winning_level_cleaning"]),
                            tex_escape(win["winning_model_tex"]),
                        ]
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


_BUILDERS = {
    "cohort_characteristics": build_cohort_characteristics_table,
    "stratified_cohort_characteristics": build_stratified_cohort_characteristics_table,
    "descriptor_catalog": build_descriptor_catalog_table,
    "decoding_winners": build_decoding_winners_table,
    "medication_contrast": build_medication_contrast_table,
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
