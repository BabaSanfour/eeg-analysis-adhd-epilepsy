"""Render publication CSV and LaTeX tabular bodies from YAML configuration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.io import read_json, read_table

from eeg_adhd_epilepsy.analysis import cohort_summary as cs
from eeg_adhd_epilepsy.analysis import descriptor_catalog as dc
from eeg_adhd_epilepsy.analysis.decoding_summary import BALANCED_ACCURACY_COLS
from eeg_adhd_epilepsy.analysis.privacy import assert_no_identifiers
from eeg_adhd_epilepsy.io.report_paths import parse_report_cli
from eeg_adhd_epilepsy.reports._common import load_decoding_labels, tex_escape
from eeg_adhd_epilepsy.utils.artifacts import (
    require_columns,
    require_key,
    write_table,
    write_text_atomic,
)
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = [
    "build_cohort_characteristics_table",
    "build_decoding_table",
    "build_decoding_winners_dataframe",
    "build_decoding_winners_table",
    "build_descriptor_catalog_table",
    "main",
    "render_decoding_winners_tex",
]

_UPPER = (*cs.STIMULANT_SUBGROUPS, *cs.ANALYSED_GROUPS, "analysed")
_LOWER = (*cs.EXCLUDED_GROUPS, "excluded", "all")
_WIN_KEYS = (
    "winning_descriptors",
    "winning_descriptors_kind",
    "winning_level",
    "winning_cleaning",
    "winning_level_cleaning",
    "winning_kind",
    "winning_model",
)
_EMPTY_WIN = {**dict.fromkeys(_WIN_KEYS, "\u2013"), "winning_model_tex": "\u2013"}
_WIN_COLS = (
    "group_label",
    "group_key",
    "cohort",
    "eye_state",
    "scope",
    "analysis_label",
    "series",
    "matched",
    "n_adhd",
    "n_non_adhd",
    "n_children",
    "highest_auc",
    "chance_p95",
    "p_highest",
    "above_chance",
    *BALANCED_ACCURACY_COLS[:-2],
    "adhd_correct_pct",
    "non_adhd_correct_pct",
    *_WIN_KEYS,
    "winning_analysis_code",
)


@dataclass(frozen=True)
class _CohortCell:
    """Formatted table cell across CSV and LaTeX variants."""

    csv_display: str
    n_value: int | str
    pct_or_range: str
    tex_display: str


def _fmt_rng(med: float | None, lo: float | None, hi: float | None, dec: int, sep: str) -> str:
    if med is None or lo is None or hi is None or not np.isfinite(med):
        return sep
    if dec == 0:
        ms = f"{int(round(med))}" if abs(med - round(med)) < 1e-9 else f"{med:.1f}"
        return f"{ms} ({int(lo)}{sep}{int(hi)})"
    return f"{float(med):.{dec}f} ({float(lo):.{dec}f}{sep}{float(hi):.{dec}f})"


def _cohort_cell(grp: Mapping[str, Any], sp: Mapping[str, Any], denom: int) -> _CohortCell:
    kind = str(require_key(sp, "kind", "cohort_row"))
    if kind == "count":
        field = str(require_key(sp, "field", "cohort_count_row"))
        val = require_key(grp, field, "cohort_group")
        if val is None:
            return _CohortCell("\u2013", "", "", "--")
        v = int(val)
        with_pct = bool(require_key(sp, "with_pct", f"cohort_row[{field}]"))
        if not with_pct:
            return _CohortCell(f"{v:,}", v, "", f"{v:,}")
        if denom <= 0:
            raise ValueError(
                f"Cannot compute percentage for zero-child denominator ({denom}) on {field!r}."
            )
        pct = 100.0 * v / denom
        return _CohortCell(f"{v:,} ({pct:.1f}%)", v, f"{pct:.1f}", f"{v:,} ({pct:.1f}\\%)")

    is_age = kind == "age_range"
    pfx = "age" if is_age else "raw_recordings_per_child"
    med, lo, hi = (grp[f"{pfx}_{s}"] for s in ("median", "min", "max"))
    dec = 1 if is_age else 0
    n_s = "" if med is None else f"{float(med):.{2 if is_age else 1}f}"
    r_s = (
        ""
        if lo is None
        else (f"{float(lo):.2f}-{float(hi):.2f}" if is_age else f"{int(lo)}-{int(hi)}")
    )
    return _CohortCell(
        _fmt_rng(med, lo, hi, dec, "\u2013"), n_s, r_s, _fmt_rng(med, lo, hi, dec, "--")
    )


def build_cohort_characteristics_table(config: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Build all-children cohort characteristics CSV DataFrame and LaTeX tabular body."""
    paths = require_key(config, "paths", "cohort_table_config")
    raw_med = paths.get("med_subgroups")
    med = read_json(Path(raw_med)) if raw_med is not None else None
    agg = read_json(Path(require_key(paths, "cohort_aggregates", "cohort_table_config[paths]")))
    groups = cs.normalize_cohort_aggregates(agg, med)["groups"]
    denoms = {k: int(groups[k]["n_children"]) for k in cs.ALL_GROUPS}
    rows_cfg = require_key(config, "rows", "cohort_table_config")
    upper, lower, csv_rows, order = [], [], [], 0
    for sp in rows_cfg:
        kind = str(require_key(sp, "kind", "cohort_row"))
        if kind in ("midrule", "header"):
            is_m = kind == "midrule"
            upper.append(r"\midrule" if is_m else f"{sp['tex']}" + " &" * len(_UPPER) + r" \\")
            lower.append(r"\midrule" if is_m else f"{sp['tex']}" + " &" * len(_LOWER) + r" \\")
            continue
        order += 1
        mtype = (
            "median_range"
            if kind != "count"
            else ("n_pct" if bool(require_key(sp, "with_pct", "cohort_count_row")) else "n")
        )
        cells = {k: _cohort_cell(groups[k], sp, denoms[k]) for k in cs.ALL_GROUPS}
        vals = [cells[k].csv_display for k in cs.ALL_GROUPS]
        ext = [item for k in cs.ALL_GROUPS for item in (cells[k].n_value, cells[k].pct_or_range)]
        csv_rows.append([order, sp["section"], sp["label"], mtype, *vals, *ext])
        upper.append(f"{sp['tex']} & " + " & ".join(cells[k].tex_display for k in _UPPER) + r" \\")
        lower.append(f"{sp['tex']} & " + " & ".join(cells[k].tex_display for k in _LOWER) + r" \\")
    tex = str(require_key(config, "tex_template", "cohort_table_config"))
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
    paths = require_key(config, "paths", "descriptor_catalog_config")
    desc_y = Path(require_key(paths, "descriptors_yaml", "descriptor_catalog_config[paths]"))
    labels = load_decoding_labels(
        Path(require_key(paths, "labels", "descriptor_catalog_config[paths]"))
    )
    raw_fits = paths.get("fits_parquet")
    fits_p = Path(raw_fits) if raw_fits is not None else None
    cat_df = dc.build_descriptor_catalog(
        desc_y, fits_parquet=fits_p, catalog_cfg=config, labels=labels
    )
    if fits_p is None and paths.get("descriptor_catalog") is not None:
        pre_path = Path(paths["descriptor_catalog"])
        pre = read_table(pre_path, drop_all_empty=False)
        require_columns(pre, ("code_name", "level"), str(pre_path))
        if int(pre["code_name"].duplicated().sum()):
            raise ValueError(f"{pre_path}: duplicate code_name rows.")
        if set(pre["code_name"].astype(str)) != set(cat_df["code_name"].astype(str)):
            diff = sorted(set(pre["code_name"].astype(str)) ^ set(cat_df["code_name"].astype(str)))
            raise ValueError(f"{pre_path}: code_name mismatch with YAML catalog: {diff}")
        lm = dict(zip(pre["code_name"].astype(str), pre["level"].astype(str), strict=True))
        cat_df["level"] = cat_df["code_name"].map(lm)

    hdrs = dc.group_headers_tex(desc_y, catalog_cfg=config)
    lines, cur = [str(require_key(config, "tex_header", "descriptor_catalog_config"))], None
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


def _resolve_winners_specs(
    config: Mapping[str, Any], labels: Mapping[str, Any]
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, Any]]]:
    cohort_groups = require_key(labels, "cohort_groups", "decoding_labels")
    table_scopes = require_key(labels, "table_scopes", "decoding_labels")
    series_cfg = require_key(labels, "series", "decoding_labels")

    if "groups" in config:
        groups = [dict(g) for g in config["groups"]]
    else:
        groups = [
            {
                "key": str(gk),
                "cohort": str(cohort_groups[str(gk)]["cohort"]),
                "label": str(cohort_groups[str(gk)]["label"]),
                "tex_label": str(cohort_groups[str(gk)]["tex_label"]),
            }
            for gk in require_key(config, "group_keys", "decoding_winners_config")
        ]

    if "scopes" in config:
        scopes = [dict(s) for s in config["scopes"]]
    else:
        scopes = [
            {"scope": str(sc), "label": str(table_scopes[str(sc)])}
            for sc in require_key(config, "scope_keys", "decoding_winners_config")
        ]

    analyses = []
    for asp in require_key(config, "analyses", "decoding_winners_config"):
        ser = str(require_key(asp, "series", "winners_analysis"))
        label = str(asp["label"]) if "label" in asp else str(series_cfg[ser]["table_label"])
        analyses.append({**asp, "series": ser, "label": label})
    return groups, scopes, analyses


def _load_winners_context(
    config: Mapping[str, Any],
) -> tuple[Mapping[str, Any], list[dict[str, str]], list[dict[str, str]], list[dict[str, Any]]]:
    paths = require_key(config, "paths", "decoding_winners_config")
    labels = load_decoding_labels(
        Path(require_key(paths, "labels", "decoding_winners_config[paths]"))
    )
    grps, scopes, anas = _resolve_winners_specs(config, labels)
    return labels, grps, scopes, anas


def _build_winners_dataframe(
    config: Mapping[str, Any],
    labels: Mapping[str, Any],
    grps: Sequence[Mapping[str, str]],
    scopes: Sequence[Mapping[str, str]],
    anas: Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    paths = require_key(config, "paths", "decoding_winners_config")
    ch_path = Path(require_key(paths, "chance_summary", "decoding_winners_config[paths]"))
    ch = read_table(ch_path, drop_all_empty=False)
    require_columns(
        ch,
        (
            "cohort",
            "target",
            "scope",
            "matched",
            "kind",
            "search_variant",
            "n_pos_best",
            "n_neg_best",
            "n_children_best",
            "highest_auc",
            "chance_p95",
            "p_highest",
            "above_chance",
            "best_analysis",
        ),
        str(ch_path),
    )
    if int(ch["search_variant"].isna().sum()):
        raise ValueError(f"{ch_path}: 'search_variant' contains missing values.")
    ch_all = ch.loc[ch["search_variant"].astype(str) == "all"]
    grouped_ch = {
        key: grp
        for key, grp in ch_all.groupby(
            [
                ch_all["cohort"],
                ch_all["target"],
                ch_all["scope"],
                ch_all["matched"].astype(bool),
                ch_all["kind"],
            ],
            sort=False,
        )
    }

    raw_ba = paths.get("balanced_accuracy")
    ba_idx: dict[tuple[str, str, str], pd.Series] | None = None
    if raw_ba is not None:
        ba_path = Path(raw_ba)
        ba = read_table(ba_path, drop_all_empty=False)
        require_columns(ba, ("cohort", "scope", "series", *BALANCED_ACCURACY_COLS), str(ba_path))
        ba_idx = {}
        for _, r in ba.iterrows():
            key = (str(r["cohort"]), str(r["scope"]), str(r["series"]))
            if key in ba_idx:
                raise ValueError(f"{ba_path}: duplicate balanced_accuracy row for {key}.")
            ba_idx[key] = r

    raw_fn = paths.get("feature_names")
    if raw_fn is not None:
        desc_m, sub_m = dc.load_descriptor_label_maps(feature_names_csv=Path(raw_fn))
    else:
        desc_y = Path(require_key(paths, "descriptors_yaml", "decoding_winners_config[paths]"))
        cat_cfg_p = Path(
            require_key(paths, "descriptor_catalog_table", "decoding_winners_config[paths]")
        )
        desc_m, sub_m = dc.load_descriptor_label_maps(
            descriptors_yaml=desc_y,
            catalog_cfg=load_yaml_config(cat_cfg_p),
            labels=labels,
        )

    target = str(require_key(config, "target", "decoding_winners_config"))
    rows: list[tuple[Any, ...]] = []

    for gs in grps:
        coh = str(require_key(gs, "cohort", "winners_group"))
        for es in scopes:
            sc = str(require_key(es, "scope", "winners_scope"))
            for asp in anas:
                ser = str(asp["series"])
                is_m = bool(asp["matched"])
                kind = str(asp["kind"])
                ch_key = (coh, target, sc, is_m, kind)
                if ch_key not in grouped_ch:
                    raise KeyError(f"Missing chance_summary entry for {ch_key}.")
                hit = grouped_ch[ch_key]
                if len(hit) != 1:
                    raise ValueError(f"Expected 1 chance_summary row for {ch_key}, got {len(hit)}.")
                row = hit.iloc[0]
                is_meta = kind == "metadata"

                needs_ba = "bal_acc_pct" not in row or pd.isna(row["bal_acc_pct"])
                if needs_ba:
                    if ba_idx is None:
                        raise KeyError(
                            f"Missing balanced accuracy for {ch_key} and no balanced_accuracy path."
                        )
                    ba_key = (coh, sc, ser)
                    if ba_key not in ba_idx:
                        raise KeyError(f"Missing balanced_accuracy row for {ba_key}.")
                    ba_s = ba_idx[ba_key]
                else:
                    ba_s = row

                n_pos = int(round(row["n_pos_best"]))
                n_neg = int(round(row["n_neg_best"]))
                n_tot = int(round(row["n_children_best"]))
                bp, bl, bh, sens, spec = (float(ba_s[c]) for c in BALANCED_ACCURACY_COLS)
                hi = float(row["highest_auc"])
                if is_meta:
                    c95, pv, abv, wcode, win = float("nan"), float("nan"), False, "", _EMPTY_WIN
                else:
                    c95 = float(row["chance_p95"])
                    pv = float(row["p_highest"])
                    abv = bool(row["above_chance"])
                    wcode = str(row["best_analysis"]).strip()
                    if not np.isfinite(c95) or not np.isfinite(pv) or not wcode:
                        raise ValueError(f"Incomplete descriptor winner fields for {ch_key}.")
                    win = dc.parse_winning_analysis(wcode, desc_m, sub_m, labels)
                m_v = (str(gs["label"]), str(gs["key"]), coh, str(es["label"]), sc)
                a_v = (str(asp["label"]), ser, is_m, n_pos, n_neg, n_tot, hi, c95, pv, abv)
                rows.append(
                    (*m_v, *a_v, bp, bl, bh, sens, spec, *(win[k] for k in _WIN_KEYS), wcode)
                )

    df = pd.DataFrame(rows, columns=_WIN_COLS)
    assert_no_identifiers(df.columns, "decoding_winners_table")
    return df


def build_decoding_winners_dataframe(config: Mapping[str, Any]) -> pd.DataFrame:
    """Assemble the canonical decoding-winners DataFrame from ``config``."""
    labels, grps, scopes, anas = _load_winners_context(config)
    return _build_winners_dataframe(config, labels, grps, scopes, anas)


def _render_winners_tex(
    df: pd.DataFrame,
    config: Mapping[str, Any],
    labels: Mapping[str, Any],
    grps: Sequence[Mapping[str, Any]],
    scopes: Sequence[Mapping[str, str]],
    anas: Sequence[Mapping[str, Any]],
) -> str:
    hdr = str(require_key(config, "tex_header", "decoding_winners_config"))
    pb_width = float(require_key(config, "parbox_width_mm", "decoding_winners_config"))
    model_names = require_key(labels, "model", "decoding_labels")
    model_tex_cfg = require_key(labels, "model_tex", "decoding_labels")
    model_tex_by_name = {
        str(name): str(require_key(model_tex_cfg, code, "decoding_labels[model_tex]"))
        for code, name in model_names.items()
    }
    n_ana = len(anas)
    n_pg = len(scopes) * n_ana
    grp_tex = {str(g["key"]): str(g["tex_label"]) for g in grps}
    lines = [hdr]
    row_iter = df.itertuples(index=False)

    for g_idx, gs in enumerate(grps):
        g_key = str(gs["key"])
        gt = grp_tex[g_key]
        for i in range(n_pg):
            rec = next(row_iter)
            is_meta = str(rec.series) == "matching_variables_only"
            pb = f"\\parbox[t]{{{pb_width:g}mm}}{{\\raggedright {gt}}}"
            gc = f"\\multirow[t]{{{n_pg}}}{{*}}[0pt]{{{pb}}}" if i == 0 else ""
            ec = tex_escape(rec.eye_state) if i % n_ana == 0 else ""
            ba_c = (
                f"{rec.bal_acc_pct:.1f} [{rec.bal_acc_ci95_lo:.1f}--{rec.bal_acc_ci95_hi:.1f}]"
                if np.isfinite(rec.bal_acc_pct)
                else "--"
            )
            cl_c = (
                f"{rec.adhd_correct_pct:.1f} / {rec.non_adhd_correct_pct:.1f}"
                if np.isfinite(rec.bal_acc_pct)
                else "--"
            )
            t2 = ["--", "--"] if is_meta else [f"{rec.chance_p95:.3f}", f"{rec.p_highest:.3f}"]
            if is_meta:
                t3 = ["--", "--", "--"]
            else:
                model_tex = require_key(
                    model_tex_by_name, str(rec.winning_model), "decoding_labels[model_tex]"
                )
                t3 = [
                    tex_escape(rec.winning_descriptors_kind),
                    tex_escape(rec.winning_level_cleaning),
                    tex_escape(model_tex),
                ]
            c_tex = [
                gc,
                ec,
                tex_escape(rec.analysis_label),
                f"{int(rec.n_adhd)} / {int(rec.n_non_adhd)}",
                f"{rec.highest_auc:.3f}",
                *t2,
            ]
            lines.append(" & ".join([*c_tex, ba_c, cl_c, *t3]) + r" \\")
            if (i + 1) % n_ana == 0 and i < n_pg - 1:
                lines.append(r"\addlinespace[0.8pt]")
        if g_idx < len(grps) - 1:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\endgroup", ""])
    return "\n".join(lines)


def render_decoding_winners_tex(df: pd.DataFrame, config: Mapping[str, Any]) -> str:
    """Render the 12-column LaTeX tabular body from a built decoding-winners DataFrame."""
    labels, grps, scopes, anas = _load_winners_context(config)
    return _render_winners_tex(df, config, labels, grps, scopes, anas)


def build_decoding_winners_table(config: Mapping[str, Any]) -> tuple[pd.DataFrame, str]:
    """Build comparison winners CSV DataFrame and 12-column LaTeX tabular body."""
    labels, grps, scopes, anas = _load_winners_context(config)
    df = _build_winners_dataframe(config, labels, grps, scopes, anas)
    return df, _render_winners_tex(df, config, labels, grps, scopes, anas)


_BUILDERS = {
    "cohort_characteristics": build_cohort_characteristics_table,
    "descriptor_catalog": build_descriptor_catalog_table,
    "decoding_winners": build_decoding_winners_table,
}


def build_decoding_table(config: Mapping[str, Any]) -> tuple[Path, Path]:
    """Build and write configured CSV and LaTeX tabular files."""
    csv_df, tex_body = _BUILDERS[str(require_key(config, "table_type", "table_config"))](config)
    out = require_key(config, "outputs", "table_config")
    csv_path = write_table(csv_df, Path(require_key(out, "csv_path", "outputs")))
    tex_path = Path(require_key(out, "tex_path", "outputs"))
    write_text_atomic(tex_path, tex_body)
    return csv_path, tex_path


def main(argv: Sequence[str] | None = None) -> tuple[Path, Path]:
    """CLI entry point registered as ``eeg-decoding-table``."""
    raw, _, paths, out_dir, _ = parse_report_cli(argv, "Render a CSV/LaTeX table.")
    out_raw = require_key(raw, "outputs", "table_config")
    stem = str(require_key(out_raw, "table_stem", "outputs"))
    raw_csv_name = out_raw.get("csv_name")
    raw_tex_name = out_raw.get("tex_name")
    outputs = {
        "output_dir": out_dir,
        "csv_path": out_dir / (str(raw_csv_name) if raw_csv_name is not None else f"{stem}.csv"),
        "tex_path": out_dir / (str(raw_tex_name) if raw_tex_name is not None else f"{stem}.tex"),
    }
    return build_decoding_table({**raw, "paths": paths, "outputs": outputs})


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-table``."""
    main()


if __name__ == "__main__":
    cli()
