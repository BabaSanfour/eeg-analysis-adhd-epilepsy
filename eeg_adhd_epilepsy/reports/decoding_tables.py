"""Render publication CSV and LaTeX tabular bodies from YAML configuration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.io import read_json, read_table

from eeg_adhd_epilepsy.analysis import cohort_summary as cs
from eeg_adhd_epilepsy.analysis import descriptor_catalog as dc
from eeg_adhd_epilepsy.analysis.decoding_summary import assert_no_identifiers
from eeg_adhd_epilepsy.io import write_table
from eeg_adhd_epilepsy.io.report_paths import parse_report_cli
from eeg_adhd_epilepsy.reports._common import tex_escape
from eeg_adhd_epilepsy.utils.artifacts import write_text_atomic
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = [
    "build_cohort_characteristics_table",
    "build_decoding_table",
    "build_decoding_winners_table",
    "build_descriptor_catalog_table",
    "main",
]

_UPPER = (*cs.STIMULANT_SUBGROUPS, *cs.ANALYSED_GROUPS, "analysed")
_LOWER = (*cs.EXCLUDED_GROUPS, "excluded", "all")
_REPORTS = Path(__file__).resolve().parents[2] / "configs" / "reports"
_BA_COLS = ("bal_acc_pct", "bal_acc_ci95_lo", "bal_acc_ci95_hi", "sens_pct", "spec_pct")
_WIN_KEYS = (
    "winning_descriptors winning_descriptors_kind winning_level winning_cleaning "
    "winning_level_cleaning winning_kind winning_model"
).split()
_EMPTY_WIN = {**dict.fromkeys(_WIN_KEYS, "\u2013"), "winning_model_tex": "\u2013"}
_WIN_COLS = (
    "group_label group_key cohort eye_state scope analysis_label series matched "
    "n_adhd n_non_adhd n_children highest_auc chance_p95 p_value above_chance "
    "bal_acc_pct bal_acc_ci95_lo bal_acc_ci95_hi adhd_correct_pct non_adhd_correct_pct "
    f"{' '.join(_WIN_KEYS)} winning_analysis_code"
).split()


def _fmt_rng(med: float | None, lo: float | None, hi: float | None, dec: int, sep: str) -> str:
    if med is None or lo is None or hi is None or not np.isfinite(med):
        return sep
    if dec == 0:
        ms = f"{int(round(med))}" if abs(med - round(med)) < 1e-9 else f"{med:.1f}"
        return f"{ms} ({int(lo)}{sep}{int(hi)})"
    return f"{float(med):.{dec}f} ({float(lo):.{dec}f}{sep}{float(hi):.{dec}f})"


def _cohort_cell(grp: Mapping[str, Any], sp: Mapping[str, Any], denom: int) -> tuple[Any, ...]:
    if str(sp["kind"]) == "count":
        val = grp[sp["field"]]
        if val is None:
            return ("\u2013", "", "", "--")
        v = int(val)
        if not bool(sp.get("with_pct", True)):
            return (f"{v:,}", v, "", f"{v:,}")
        pct = 100.0 * v / max(1, denom)
        return (f"{v:,} ({pct:.1f}%)", v, f"{pct:.1f}", f"{v:,} ({pct:.1f}\\%)")
    is_age = str(sp["kind"]) == "age_range"
    pfx = "age" if is_age else "raw_recordings_per_child"
    med, lo, hi = (grp[f"{pfx}_{s}"] for s in ("median", "min", "max"))
    dec = 1 if is_age else 0
    n_s = "" if med is None else f"{float(med):.{2 if is_age else 1}f}"
    r_s = (
        ""
        if lo is None
        else (f"{float(lo):.2f}-{float(hi):.2f}" if is_age else f"{int(lo)}-{int(hi)}")
    )
    return (_fmt_rng(med, lo, hi, dec, "\u2013"), n_s, r_s, _fmt_rng(med, lo, hi, dec, "--"))


def build_cohort_characteristics_table(config: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Build all-children cohort characteristics CSV DataFrame and LaTeX tabular body."""
    paths = config["paths"]
    med = read_json(Path(paths["med_subgroups"])) if paths.get("med_subgroups") else None
    agg = read_json(Path(paths["cohort_aggregates"]))
    groups = cs.normalize_cohort_aggregates(agg, med)["groups"]
    denoms = {k: int(groups[k]["n_children"]) for k in cs.ALL_GROUPS}
    defaults = load_yaml_config(_REPORTS / "decoding_cohort_table.yaml")
    upper, lower, csv_rows, order = [], [], [], 0
    for sp in config.get("rows") or defaults["rows"]:
        kind = str(sp["kind"])
        if kind in ("midrule", "header"):
            is_m = kind == "midrule"
            upper.append(r"\midrule" if is_m else f"{sp['tex']}" + " &" * len(_UPPER) + r" \\")
            lower.append(r"\midrule" if is_m else f"{sp['tex']}" + " &" * len(_LOWER) + r" \\")
            continue
        order += 1
        mtype = (
            "median_range" if kind != "count" else ("n_pct" if sp.get("with_pct", True) else "n")
        )
        c = {k: _cohort_cell(groups[k], sp, denoms[k]) for k in cs.ALL_GROUPS}
        vals = [c[k][0] for k in cs.ALL_GROUPS]
        ext = [v for k in cs.ALL_GROUPS for v in c[k][1:3]]
        csv_rows.append([order, sp["section"], sp["label"], mtype, *vals, *ext])
        upper.append(f"{sp['tex']} & " + " & ".join(c[k][3] for k in _UPPER) + r" \\")
        lower.append(f"{sp['tex']} & " + " & ".join(c[k][3] for k in _LOWER) + r" \\")
    tex = str(config.get("tex_template") or defaults["tex_template"])
    toks = {
        "__ANA__": f"{denoms['analysed']:,}",
        "__STIM__": f"{denoms['adhd_stimulant']:,}",
        "__EXC__": f"{denoms['excluded']:,}",
        "__UPPER__": "\n".join(upper),
        "__LOWER__": "\n".join(lower),
    }
    for tok, val in toks.items():
        tex = tex.replace(tok, val)
    sub_c = [x for k in cs.ALL_GROUPS for x in (f"{k}_n", f"{k}_pct")]
    cols = ["row_order", "section", "characteristic", "metric_type", *cs.ALL_GROUPS, *sub_c]
    out_df = pd.DataFrame(csv_rows, columns=cols)
    assert_no_identifiers(out_df.columns, "cohort_characteristics_table")
    return out_df, tex


def build_descriptor_catalog_table(config: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Build 46-descriptor CSV DataFrame and LaTeX tabular body."""
    paths = config["paths"]
    desc_y = Path(paths.get("descriptors_yaml") or _REPORTS.parent / "descriptors.yaml")
    cat_cfg = config
    if "group_headers_tex" not in cat_cfg:
        cat_cfg = load_yaml_config(_REPORTS / "descriptor_catalog_table.yaml")
    fits_p = Path(paths["fits_parquet"]) if paths.get("fits_parquet") else None
    cat_df = dc.build_descriptor_catalog(desc_y, fits_parquet=fits_p, catalog_cfg=cat_cfg)
    if fits_p is None and paths.get("descriptor_catalog"):
        pre = read_table(Path(paths["descriptor_catalog"]), drop_all_empty=False)
        if "level" in pre.columns and set(pre["code_name"]) == set(cat_df["code_name"]):
            lm = dict(zip(pre["code_name"].astype(str), pre["level"].astype(str), strict=True))
            cat_df["level"] = cat_df["code_name"].map(lm)
    hdrs = dc.group_headers_tex(desc_y, catalog_cfg=cat_cfg)
    lines, cur = [str(cat_cfg["tex_header"])], None
    for _, r in cat_df.iterrows():
        sub = str(r["subfamily_code"])
        if sub != cur:
            if cur is not None:
                lines.append(r"\midrule")
            lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{{hdrs[sub]}}} \\\\")
            cur = sub
        row_s = f"{r['tex_name']} & {r['tex_definition']} & {r['tex_parameters']} & {r['level']}"
        lines.append(row_s + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}%", ""])
    out_df = cat_df[list(dc.CSV_COLUMNS)].copy()
    assert_no_identifiers(out_df.columns, "descriptor_catalog_table")
    return out_df, "\n".join(lines)


def build_decoding_winners_table(config: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Build comparison winners CSV DataFrame and 12-column LaTeX tabular body."""
    paths = config["paths"]
    ch = read_table(Path(paths["chance_summary"]), drop_all_empty=False)
    if "search_variant" in ch.columns and (ch["search_variant"] == "all").any():
        ch = ch.loc[ch["search_variant"] == "all"]
    ch_idx = ch.assign(_m=ch["matched"].astype(bool)).set_index(
        ["cohort", "target", "scope", "_m", "kind"]
    )
    ba_idx = None
    if paths.get("balanced_accuracy"):
        ba = read_table(Path(paths["balanced_accuracy"]), drop_all_empty=False)
        ba_idx = {
            (str(r["cohort"]), str(r["scope"]), str(r["series"])): r for _, r in ba.iterrows()
        }
    fn_p = Path(paths["feature_names"]) if paths.get("feature_names") else None
    dy_p = Path(paths["descriptors_yaml"]) if paths.get("descriptors_yaml") else None
    desc_m, sub_m = dc.load_descriptor_label_maps(feature_names_csv=fn_p, descriptors_yaml=dy_p)
    hdr = config.get("tex_header")
    if not hdr:
        hdr = load_yaml_config(_REPORTS / "decoding_winners_table.yaml")["tex_header"]
    target = str(config.get("target", "med_adhd_vs_ctrl"))
    grps, scopes, anas = list(config["groups"]), list(config["scopes"]), list(config["analyses"])
    n_ana, n_pg, rows, lines = len(anas), len(scopes) * len(anas), [], [str(hdr)]
    for g_idx, gs in enumerate(grps):
        i = 0
        for es in scopes:
            for asp in anas:
                coh, sc, ser = str(gs["cohort"]), str(es["scope"]), str(asp["series"])
                is_m, kind = bool(asp["matched"]), str(asp["kind"])
                hit = ch_idx.loc[(coh, target, sc, is_m, kind)]
                row = hit.iloc[0] if isinstance(hit, pd.DataFrame) else hit
                is_meta, ba_s = kind == "metadata", row
                if ba_idx is not None and pd.isna(row.get("bal_acc_pct")):
                    k1, k2 = (coh, sc, ser), (coh, sc, "covariates_only" if is_meta else ser)
                    ba_s = ba_idx[k1] if k1 in ba_idx else ba_idx.get(k2, row)
                np_ = int(round(row["n_pos_best"]))
                nn_ = int(round(row["n_neg_best"]))
                nt_ = int(round(row["n_children_best"]))
                bp, bl, bh, sens, spec = (float(ba_s.get(c, np.nan)) for c in _BA_COLS)
                hi = float(row["highest_auc"])
                if is_meta:
                    c95, pv, abv, wcode, win = float("nan"), float("nan"), False, "", _EMPTY_WIN
                else:
                    c95 = float(row["chance_p95"])
                    pv = float(row["p_highest" if "p_highest" in row else "p_value"])
                    abv = bool(row["above_chance"])
                    rw = row.get("best_analysis")
                    wcode = str(rw if pd.notna(rw) and str(rw).strip() else row["highest_analysis"])
                    win = dc.parse_winning_analysis(wcode, desc_m, sub_m)
                m_v = (str(gs["label"]), str(gs["key"]), coh, str(es["label"]), sc)
                a_v = (str(asp["label"]), ser, is_m, np_, nn_, nt_, hi, c95, pv, abv)
                rows.append(
                    (*m_v, *a_v, bp, bl, bh, sens, spec, *(win[k] for k in _WIN_KEYS), wcode)
                )
                gt = str(gs.get("tex_label", gs["label"]))
                pb = f"\\parbox[t]{{11.5mm}}{{\\raggedright {gt}}}"
                gc = f"\\multirow[t]{{{n_pg}}}{{*}}[0pt]{{{pb}}}" if i == 0 else ""
                ec = tex_escape(es["label"]) if i % n_ana == 0 else ""
                ba_c = f"{bp:.1f} [{bl:.1f}--{bh:.1f}]" if np.isfinite(bp) else "--"
                cl_c = f"{sens:.1f} / {spec:.1f}" if np.isfinite(bp) else "--"
                t2 = ["--", "--"] if is_meta else [f"{c95:.3f}", f"{pv:.3f}"]
                w_tex = ("winning_descriptors_kind", "winning_level_cleaning", "winning_model_tex")
                t3 = ["--"] * 3 if is_meta else [tex_escape(win[k]) for k in w_tex]
                c_tex = [gc, ec, tex_escape(asp["label"]), f"{np_} / {nn_}", f"{hi:.3f}", *t2]
                lines.append(" & ".join([*c_tex, ba_c, cl_c, *t3]) + r" \\")
                if (i + 1) % n_ana == 0 and i < n_pg - 1:
                    lines.append(r"\addlinespace[0.8pt]")
                i += 1
        if g_idx < len(grps) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\endgroup", ""])
    df = pd.DataFrame(rows, columns=_WIN_COLS)
    assert_no_identifiers(df.columns, "decoding_winners_table")
    return df, "\n".join(lines)


_BUILDERS = {
    "cohort_characteristics": build_cohort_characteristics_table,
    "descriptor_catalog": build_descriptor_catalog_table,
    "decoding_winners": build_decoding_winners_table,
}


def build_decoding_table(config: Mapping[str, Any]) -> tuple[Path, Path]:
    """Build and write configured CSV and LaTeX tabular files."""
    csv_df, tex_body = _BUILDERS[str(config["table_type"])](config)
    out = config["outputs"]
    csv_path = write_table(csv_df, Path(out["csv_path"]))
    tex_path = Path(out["tex_path"])
    write_text_atomic(tex_path, tex_body)
    return csv_path, tex_path


def main(argv: Sequence[str] | None = None) -> tuple[Path, Path]:
    """CLI entry point registered as ``eeg-decoding-table``."""
    raw, cfg_file, paths, out_dir, _ = parse_report_cli(argv, "Render a CSV/LaTeX table.")
    out_raw = raw["outputs"]
    stem = str(out_raw.get("table_stem", cfg_file.stem))
    outputs = {
        "output_dir": out_dir,
        "csv_path": out_dir / str(out_raw.get("csv_name", f"{stem}.csv")),
        "tex_path": out_dir / str(out_raw.get("tex_name", f"{stem}.tex")),
    }
    return build_decoding_table({**raw, "paths": paths, "outputs": outputs})


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-table``."""
    main()


if __name__ == "__main__":
    cli()
