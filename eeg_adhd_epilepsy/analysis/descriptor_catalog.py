"""Canonical catalog of all 46 EEG descriptors driven by YAML configs and optional fits."""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from coco_pipe.io import read_table

from eeg_adhd_epilepsy.io import write_table
from eeg_adhd_epilepsy.reports._common import load_decoding_labels
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = [
    "CSV_COLUMNS",
    "build_descriptor_catalog",
    "group_headers_tex",
    "load_descriptor_label_maps",
    "main",
    "parse_winning_analysis",
]

CSV_COLUMNS = tuple(
    "order code_name family subfamily_code subfamily_label "
    "plain_name definition parameters level".split()
)
_ALL_COLS = (*CSV_COLUMNS[1:], "tex_name", "tex_definition", "tex_parameters")
_CFG_DIR = Path(__file__).resolve().parents[2] / "configs"
_CATALOG_YAML = _CFG_DIR / "reports" / "descriptor_catalog_table.yaml"
_DESC_YAML = _CFG_DIR / "descriptors.yaml"
_LEVEL_BY_REP = {
    frozenset({"epoch"}): "Window",
    frozenset({"recording"}): "Recording",
    frozenset({"epoch", "recording"}): "Both",
}


def _num(val: float) -> int | float:
    return int(val) if float(val).is_integer() else float(val)


def _hz(lo: float, hi: float, tex: bool = False) -> str:
    return f"{_num(lo)}--{_num(hi)}\\,Hz" if tex else f"[{_num(lo)}, {_num(hi)}) Hz"


def _render(tmpl: str, ctx: Mapping[str, Any]) -> str:
    def _sub(m: re.Match[str]) -> str:
        k, _, spec = m.group(1).partition(":")
        return format(ctx[k], spec) if k in ctx else m.group(0)

    return re.sub(r"\{([A-Za-z_]\w*(?::[^}]+)?)\}", _sub, str(tmpl))


def _context(desc_cfg: Mapping[str, Any], cat_cfg: Mapping[str, Any]) -> dict[str, Any]:
    b, p, c = (desc_cfg["families"][k] for k in ("bands", "parametric", "complexity"))
    b_seg = float(b.get("welch_segment_length", 2.0))
    fr, pw, bp = p["freq_range"], p["peak_width_limits"], c["bandpass"]
    pct = lambda x: int(round(float(x) * 100))  # noqa: E731
    return {
        "window_s": _num(float(cat_cfg.get("window_seconds", 10))),
        "band_fmin": _num(float(b["fmin"])),
        "band_fmax": _num(float(b["fmax"])),
        "band_welch_seg": _num(b_seg),
        "band_df": _num(1.0 / b_seg),
        "band_welch_ovl": pct(b.get("welch_overlap", 0.5)),
        "alpha_hz_tex": _hz(*map(float, b["bands"]["alpha"]), True),
        "param_welch_seg": _num(float(p["welch_segment_length"])),
        "param_welch_ovl": pct(p["welch_overlap"]),
        "param_fmin": _num(float(fr[0])),
        "param_fmax": _num(float(fr[1])),
        "param_pw_lo": _num(float(pw[0])),
        "param_pw_hi": _num(float(pw[1])),
        "param_max_peaks": int(p["max_n_peaks"]),
        "param_min_h": float(p["min_peak_height"]),
        "param_ap_mode": str(p["aperiodic_mode"]),
        "comp_fmin": _num(float(bp[0])),
        "comp_fmax": _num(float(bp[1])),
        **{f"{m}_{k}": v for m, kw in c["measure_kwargs"].items() for k, v in kw.items()},
    }


def _row(
    code: str, fam: str, sub: str, sub_l: str, sp: Mapping[str, Any], ctx: Mapping[str, Any]
) -> tuple[Any, ...]:
    plain = _render(sp["plain"], ctx)
    d, pr, td, tp = (_render(sp[k], ctx) for k in ("defn", "params", "tex_defn", "tex_params"))
    tn = _render(sp.get("tex_name", plain), ctx)
    return (code, fam, sub, sub_l, plain, d, pr, str(sp.get("level", "Both")), tn, td, tp)


def group_headers_tex(
    descriptors_yaml: Path | None = None, catalog_cfg: Mapping[str, Any] | None = None
) -> dict[str, str]:
    """Render LaTeX subfamily group headers from YAML templates and ``descriptors.yaml``."""
    desc_cfg = load_yaml_config(descriptors_yaml or _DESC_YAML)
    cat_cfg = dict(catalog_cfg) if catalog_cfg is not None else load_yaml_config(_CATALOG_YAML)
    ctx = _context(desc_cfg, cat_cfg)
    return {k: _render(v, ctx) for k, v in cat_cfg["group_headers_tex"].items()}


def build_descriptor_catalog(
    descriptors_yaml: Path,
    *,
    fits_parquet: Path | None = None,
    catalog_cfg: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Build the 46-row descriptor catalog from ``descriptors.yaml`` and report YAML templates."""
    desc_cfg = load_yaml_config(descriptors_yaml)
    cat_cfg = dict(catalog_cfg) if catalog_cfg is not None else load_yaml_config(_CATALOG_YAML)
    lbl = load_decoding_labels()
    fam, sub, ctx = lbl["families"], lbl["subfamilies"], _context(desc_cfg, cat_cfg)
    b_cfg = desc_cfg["families"]["bands"]
    bands = {str(k): (float(v[0]), float(v[1])) for k, v in b_cfg["bands"].items()}
    bt, rows = cat_cfg["band_templates"], []
    for pre in ("log_abs", "rel", "abs"):
        for b, lh in bands.items():
            fc = {**ctx, "band": b, "bcap": b.capitalize()}
            fc.update(hz_tex=_hz(*lh, True), hz_plain=_hz(*lh))
            rows.append(_row(f"{pre}_{b}", fam["bands"], pre, sub[pre], bt[pre], fc))
    cfg_r = [tuple(map(str, pair)) for pair in b_cfg["ratio_pairs"]]
    first = [tuple(map(str, pair)) for pair in cat_cfg.get("ratio_first", ())]
    for num, den in [p for p in first if p in cfg_r] + [p for p in cfg_r if p not in first]:
        n_lh, d_lh = bands[num], bands[den]
        fc = {**ctx, "num": num, "den": den, "num_cap": num.capitalize()}
        fc.update(num_hz=_hz(*n_lh), den_hz=_hz(*d_lh))
        fc.update(num_hz_tex=_hz(*n_lh, True), den_hz_tex=_hz(*d_lh, True))
        rows.append(
            _row(f"agg_ratio_{num}_{den}", fam["bands"], "ratio", sub["ratio"], bt["ratio"], fc)
        )
    for fk, sk in (("parametric", "parametric_specs"), ("complexity", "complexity_specs")):
        for sp in cat_cfg[sk]:
            s = str(sp["sub"])
            rows.append(_row(str(sp["code"]), fam[fk], s, sub[s], sp, ctx))
    df = pd.DataFrame(rows, columns=_ALL_COLS)
    df.insert(0, "order", range(1, len(df) + 1))
    ov = lbl.get("winning_name_overrides", {})
    df["winning_plain_name"] = df["code_name"].map(ov).fillna(df["plain_name"])
    if fits_parquet is not None:
        fits = read_table(Path(fits_parquet).expanduser(), drop_all_empty=False)
        d_f = fits.loc[fits["analysis_mode"] == "descriptor"]
        reps = d_f.groupby("unit_name")["representation"].apply(
            lambda s: frozenset(s.dropna().astype(str))
        )
        if set(reps.index) != set(df["code_name"]):
            diff = sorted(set(reps.index) ^ set(df["code_name"]))
            raise ValueError(f"Fits mismatch catalog: {diff}")
        df["level"] = df["code_name"].map(lambda c: _LEVEL_BY_REP[reps[c]])
    return df


def load_descriptor_label_maps(
    *, feature_names_csv: Path | None = None, descriptors_yaml: Path | None = None
) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(descriptor_code -> label, subfamily_code -> label)`` maps."""
    if feature_names_csv is not None:
        df = read_table(Path(feature_names_csv).expanduser(), drop_all_empty=False)
        kc, vc = "code", "plain_name"
    else:
        df, kc, vc = (
            build_descriptor_catalog(descriptors_yaml or _DESC_YAML),
            "code_name",
            "winning_plain_name",
        )
    return (
        dict(zip(df[kc].astype(str), df[vc].astype(str), strict=True)),
        dict(zip(df["subfamily_code"].astype(str), df["subfamily_label"].astype(str))),
    )


def parse_winning_analysis(
    analysis_code: str, desc_map: Mapping[str, str], subfam_map: Mapping[str, str]
) -> dict[str, str]:
    """Decode a 7-part pipe-delimited ``analysis_key`` into human-readable YAML labels."""
    cln, lvl, kind, item, sel, red, mod = str(analysis_code).split("|")
    lbl, pca = load_decoding_labels(), ""
    if kind == "flat":
        if red != "all_dimensions":
            pca = "PCA 95%" if red == "pca_0.95" else f"PCA {red.removeprefix('pca_')}"
        desc = f"All descriptors ({pca})" if pca else "All descriptors"
    elif kind == "subfamily":
        desc = str(subfam_map[item])
    else:
        desc = str(desc_map[item]) if kind == "descriptor" else f"Electrode {item}"
    kb = lbl["kind"][kind]
    k_disp, k_brk = (
        (f"{kb} (forward selection)", f"{kb}, forward selection") if sel == "sfs" else (kb, kb)
    )
    w_dk = f"All descriptors ({k_brk}, {pca})" if pca else f"{desc} ({k_brk})"
    return {
        "winning_descriptors": desc,
        "winning_descriptors_kind": w_dk,
        "winning_level": lbl["level"][lvl],
        "winning_cleaning": lbl["cleaning"][cln],
        "winning_level_cleaning": f"{lbl['level_prefix'][lvl]}; {lbl['cleaning_short'][cln]}",
        "winning_kind": k_disp,
        "winning_model": lbl["model"][mod],
        "winning_model_tex": lbl["model_tex"][mod],
    }


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point to build and write the verified descriptor catalog table."""
    p = argparse.ArgumentParser(description="Build verified EEG descriptor catalog table.")
    p.add_argument("--descriptors-yaml", type=Path, required=True)
    p.add_argument("--fits-parquet", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    df = build_descriptor_catalog(a.descriptors_yaml, fits_parquet=a.fits_parquet)
    return write_table(df[list(CSV_COLUMNS)], Path(a.output).expanduser().resolve())


def cli() -> None:
    """Console entry point registered as ``eeg-descriptor-catalog``."""
    main()


if __name__ == "__main__":
    cli()
