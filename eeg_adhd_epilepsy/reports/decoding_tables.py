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
from eeg_adhd_epilepsy.analysis.decoding_summary import BALANCED_ACCURACY_COLS
from eeg_adhd_epilepsy.io.report_paths import parse_report_cli
from eeg_adhd_epilepsy.utils.artifacts import write_table, write_text_atomic
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = (
    "build_cohort_characteristics_table build_decoding_table build_decoding_winners_table "
    "build_descriptor_catalog_table main"
).split()

_UPPER = (*cs.STIMULANT_SUBGROUPS, *cs.ANALYSED_GROUPS, "analysed")
_LOWER = (*cs.EXCLUDED_GROUPS, "excluded", "all")
_WIN_KEYS = (
    "winning_descriptors winning_descriptors_kind winning_level winning_cleaning "
    "winning_level_cleaning winning_kind winning_model"
).split()
_EMPTY_WIN = {**dict.fromkeys(_WIN_KEYS, "\u2013"), "winning_model_tex": "\u2013"}
_WIN_COLS = [
    *"group_label group_key cohort eye_state scope analysis_label series matched".split(),
    *"n_adhd n_non_adhd n_children highest_auc chance_p95 p_highest above_chance".split(),
    *BALANCED_ACCURACY_COLS[:-2],
    "adhd_correct_pct",
    "non_adhd_correct_pct",
    *_WIN_KEYS,
    "winning_analysis_code",
]


def build_cohort_characteristics_table(config: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Build all-children cohort characteristics CSV DataFrame and LaTeX tabular body."""
    paths = config["paths"]
    med = read_json(Path(paths["med_subgroups"])) if paths.get("med_subgroups") else None
    groups = cs.normalize_cohort_aggregates(read_json(Path(paths["cohort_aggregates"])), med)[
        "groups"
    ]
    denoms = {k: int(groups[k]["n_children"]) for k in cs.ALL_GROUPS}
    upper, lower, csv_rows, order = [], [], [], 0

    for sp in config["rows"]:
        kind = str(sp["kind"])
        if kind in ("midrule", "header"):
            is_m = kind == "midrule"
            upper.append(r"\midrule" if is_m else f"{sp['tex']}" + " &" * len(_UPPER) + r" \\")
            lower.append(r"\midrule" if is_m else f"{sp['tex']}" + " &" * len(_LOWER) + r" \\")
            continue
        order += 1
        mtype = "median_range" if kind != "count" else ("n_pct" if sp["with_pct"] else "n")
        cells: dict[str, tuple[str, int | str, str, str]] = {}
        for k in cs.ALL_GROUPS:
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
        vals = [cells[k][0] for k in cs.ALL_GROUPS]
        ext = [item for k in cs.ALL_GROUPS for item in (cells[k][1], cells[k][2])]
        csv_rows.append([order, sp["section"], sp["label"], mtype, *vals, *ext])
        upper.append(f"{sp['tex']} & " + " & ".join(cells[k][3] for k in _UPPER) + r" \\")
        lower.append(f"{sp['tex']} & " + " & ".join(cells[k][3] for k in _LOWER) + r" \\")

    tex = str(config["tex_template"])
    repl = (
        ("__ANA__", f"{denoms['analysed']:,}"),
        ("__STIM__", f"{denoms['adhd_stimulant']:,}"),
        ("__EXC__", f"{denoms['excluded']:,}"),
        ("__UPPER__", "\n".join(upper)),
        ("__LOWER__", "\n".join(lower)),
    )
    for tok, val in repl:
        tex = tex.replace(tok, val)
    sub_c = [x for k in cs.ALL_GROUPS for x in (f"{k}_n", f"{k}_pct")]
    cols = ["row_order", "section", "characteristic", "metric_type", *cs.ALL_GROUPS, *sub_c]
    return pd.DataFrame(csv_rows, columns=cols), tex


def build_descriptor_catalog_table(config: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Build 46-descriptor CSV DataFrame and LaTeX tabular body."""
    paths = config["paths"]
    labels = load_yaml_config(Path(paths["labels"]))
    fits_p = Path(paths["fits_parquet"]) if paths.get("fits_parquet") else None
    cat_df = dc.build_descriptor_catalog(
        Path(paths["descriptors_yaml"]), fits_parquet=fits_p, catalog_cfg=config, labels=labels
    )
    if fits_p is None and paths.get("descriptor_catalog"):
        pre = read_table(Path(paths["descriptor_catalog"]), drop_all_empty=False)
        pre_c, cat_c = pre["code_name"].astype(str), cat_df["code_name"].astype(str)
        if pre_c.duplicated().any() or set(pre_c) != set(cat_c):
            raise ValueError("Precomputed descriptor_catalog code_name rows mismatch YAML catalog.")
        cat_df["level"] = cat_c.map(dict(zip(pre_c, pre["level"].astype(str), strict=True)))

    hdrs, lines, cur = cat_df.attrs["group_headers_tex"], [str(config["tex_header"])], None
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
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}%", ""])
    return cat_df[list(dc.CSV_COLUMNS)].copy(), "\n".join(lines)


def build_decoding_winners_table(config: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Build comparison winners CSV DataFrame and 12-column LaTeX tabular body."""
    paths = config["paths"]
    labels = load_yaml_config(Path(paths["labels"]))
    cg, t_sc, ser_cfg = labels["cohort_groups"], labels["table_scopes"], labels["series"]
    grps = [{"key": str(k), **cg[str(k)]} for k in config["group_keys"]]
    scopes = [(str(s), str(t_sc[str(s)])) for s in config["scope_keys"]]
    anas = [
        (
            str(a["series"]),
            bool(a["matched"]),
            str(a["kind"]),
            str(a.get("label") or ser_cfg[str(a["series"])]["table_label"]),
        )
        for a in config["analyses"]
    ]
    ch = read_table(Path(paths["chance_summary"]), drop_all_empty=False)
    ch_all = ch.loc[ch["search_variant"].astype(str) == "all"]
    g_cols = ["cohort", "target", "scope", "matched", "kind"]
    ch_all = ch_all.assign(matched=ch_all["matched"].astype(bool))
    grouped_ch = {k: g for k, g in ch_all.groupby(g_cols, sort=False)}
    ba_idx: dict[tuple[str, str, str], pd.Series] | None = None
    if paths.get("balanced_accuracy"):
        ba_idx = {}
        for _, r in read_table(Path(paths["balanced_accuracy"]), drop_all_empty=False).iterrows():
            key = (str(r["cohort"]), str(r["scope"]), str(r["series"]))
            if key in ba_idx:
                raise ValueError(f"Duplicate balanced_accuracy row for {key}.")
            ba_idx[key] = r
    desc_m, sub_m = dc.load_descriptor_label_maps(
        descriptors_yaml=Path(paths["descriptors_yaml"]),
        catalog_cfg=load_yaml_config(Path(paths["descriptor_catalog_table"])),
        labels=labels,
    )

    esc_tbl = str.maketrans(
        {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_"}
    )
    esc = lambda s: str(s).translate(esc_tbl).replace("\u2013", "--").replace(" Hz", "~Hz")  # noqa: E731

    target, pb_w = str(config["target"]), float(config["parbox_width_mm"])
    n_ana, n_pg = len(anas), len(scopes) * len(anas)
    win_tex_keys = ("winning_descriptors_kind", "winning_level_cleaning", "winning_model_tex")
    rows, lines = [], [str(config["tex_header"])]
    for g_idx, gs in enumerate(grps):
        coh, i = str(gs["cohort"]), 0
        pb = f"\\parbox[t]{{{pb_w:g}mm}}{{\\raggedright {gs['tex_label']}}}"
        for sc, sc_lbl in scopes:
            for ser, is_m, kind, a_lbl in anas:
                ch_key = (coh, target, sc, is_m, kind)
                hit = grouped_ch[ch_key]
                if len(hit) != 1:
                    raise ValueError(f"Expected 1 chance_summary row for {ch_key}, got {len(hit)}.")
                row = hit.iloc[0]
                need_ba = "bal_acc_pct" not in row or pd.isna(row["bal_acc_pct"])
                ba_s = ba_idx[(coh, sc, ser)] if need_ba else row  # type: ignore[index]
                ba_v = tuple(float(ba_s[c]) for c in BALANCED_ACCURACY_COLS)
                ba, blo, bhi, adhd_c, non_c = ba_v
                if kind == "metadata":
                    c95, pv, abv, wc, win = float("nan"), float("nan"), False, "", _EMPTY_WIN
                else:
                    c95, pv = float(row["chance_p95"]), float(row["p_highest"])
                    if not (np.isfinite(c95) and np.isfinite(pv)):
                        raise ValueError(f"Non-finite chance_p95 or p_highest for {ch_key}.")
                    abv, wc = bool(row["above_chance"]), str(row["best_analysis"]).strip()
                    win = dc.parse_winning_analysis(wc, desc_m, sub_m, labels)
                cnts = (
                    int(round(row["n_pos_best"])),
                    int(round(row["n_neg_best"])),
                    int(round(row["n_children_best"])),
                )
                auc = float(row["highest_auc"])
                head = (gs["label"], gs["key"], coh, sc_lbl, sc, a_lbl, ser, is_m)
                w_vals = (*(win[k] for k in _WIN_KEYS), wc)
                rows.append((*head, *cnts, auc, c95, pv, abv, *ba_v, *w_vals))
                gc = f"\\multirow[t]{{{n_pg}}}{{*}}[0pt]{{{pb}}}" if i == 0 else ""
                ec = esc(sc_lbl) if i % n_ana == 0 else ""
                ba_c = f"{ba:.1f} [{blo:.1f}--{bhi:.1f}]" if np.isfinite(ba) else "--"
                cl_c = f"{adhd_c:.1f} / {non_c:.1f}" if np.isfinite(ba) else "--"
                is_meta = ser == "matching_variables_only"
                t2 = ["--", "--"] if is_meta else [f"{c95:.3f}", f"{pv:.3f}"]
                t3 = ["--"] * 3 if is_meta else [esc(win[k]) for k in win_tex_keys]
                c_t = [gc, ec, esc(a_lbl), f"{cnts[0]} / {cnts[1]}", f"{auc:.3f}", *t2]
                lines.append(" & ".join([*c_t, ba_c, cl_c, *t3]) + r" \\")
                if (i + 1) % n_ana == 0 and i < n_pg - 1:
                    lines.append(r"\addlinespace[0.8pt]")
                i += 1
        if g_idx < len(grps) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\endgroup", ""])
    return pd.DataFrame(rows, columns=_WIN_COLS), "\n".join(lines)


_BUILDERS = {
    "cohort_characteristics": build_cohort_characteristics_table,
    "descriptor_catalog": build_descriptor_catalog_table,
    "decoding_winners": build_decoding_winners_table,
}


def build_decoding_table(config: Mapping[str, Any]) -> tuple[Path, Path]:
    """Build and write configured CSV and LaTeX tabular files."""
    csv_df, tex_body = _BUILDERS[str(config["table_type"])](config)
    out = config["outputs"]
    csv_p, tex_p = write_table(csv_df, Path(out["csv_path"])), Path(out["tex_path"])
    write_text_atomic(tex_p, tex_body)
    return csv_p, tex_p


def main(argv: Sequence[str] | None = None) -> tuple[Path, Path]:
    """CLI entry point registered as ``eeg-decoding-table``."""
    raw, _, paths, out_dir, _ = parse_report_cli(argv, "Render a CSV/LaTeX table.")
    out_raw, stem = raw["outputs"], str(raw["outputs"]["table_stem"])
    csv_p = out_dir / str(out_raw.get("csv_name") or f"{stem}.csv")
    tex_p = out_dir / str(out_raw.get("tex_name") or f"{stem}.tex")
    out = {"output_dir": out_dir, "csv_path": csv_p, "tex_path": tex_p}
    return build_decoding_table({**raw, "paths": paths, "outputs": out})


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-table``."""
    main()


if __name__ == "__main__":
    cli()
