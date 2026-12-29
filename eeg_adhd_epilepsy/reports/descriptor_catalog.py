"""Canonical catalog of all 46 EEG descriptors driven by YAML configs and optional fits."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from coco_pipe.descriptors.configs import BandDescriptorConfig
from coco_pipe.io import read_table

from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = (
    "CSV_COLUMNS build_descriptor_catalog load_descriptor_label_maps parse_winning_analysis".split()
)

CSV_COLUMNS = tuple(
    (
        "order code_name family subfamily_code subfamily_label "
        "plain_name definition parameters level"
    ).split()
)
_ALL_COLS = (*CSV_COLUMNS[1:], "tex_name", "tex_definition", "tex_parameters")
_REP_LVL = {
    frozenset({"epoch"}): "Window",
    frozenset({"recording"}): "Recording",
    frozenset({"epoch", "recording"}): "Both",
}
_PH_RE = re.compile(r"(\\[A-Za-z]+)?\{([A-Za-z_][\w\[\]]*(?::[^}]+)?)\}")


def _render(tpl: str, mp: Mapping[str, Any]) -> str:
    return _PH_RE.sub(
        lambda m: m.group(0) if m.group(1) else ("{" + m.group(2) + "}").format_map(mp),
        str(tpl),
    )


def build_descriptor_catalog(
    descriptors_yaml: Path,
    *,
    catalog_cfg: Mapping[str, Any],
    labels: Mapping[str, Any],
    fits_parquet: Path | None = None,
) -> pd.DataFrame:
    """Build the 46-row descriptor catalog from ``descriptors.yaml`` and report YAML templates."""
    fams = load_yaml_config(descriptors_yaml)["families"]
    fam_l, sub_l = labels["families"], labels["subfamilies"]
    b_raw, p_cfg, c_cfg = fams["bands"], fams["parametric"], fams["complexity"]
    bm = BandDescriptorConfig(**b_raw)
    b_seg, mkw = float(bm.welch_segment_length), c_cfg["measure_kwargs"]
    se, ku, hu = mkw["sample_entropy"], mkw["kurtosis"], mkw["hurst_exponent"]
    a_lo, a_hi = (float(v) for v in b_raw["bands"]["alpha"])
    ctx: dict[str, Any] = {
        **catalog_cfg["versions"],
        **fams,
        "bands": bm.model_dump(),
        "window_s": float(catalog_cfg["window_seconds"]),
        "band_df": 1.0 / b_seg,
        "band_welch_ovl": int(round(float(bm.welch_overlap) * 100)),
        "param_welch_ovl": int(round(float(p_cfg["welch_overlap"]) * 100)),
        "alpha_hz_tex": f"{a_lo:g}--{a_hi:g}\\,Hz",
        "alpha_hz_plain": f"[{a_lo:g}, {a_hi:g}) Hz",
        "alpha_hz_dash": f"{a_lo:g}-{a_hi:g} Hz",
        "sample_entropy_r": float(se["tolerance"] or catalog_cfg["sample_entropy_default_r_sd"]),
        "sample_entropy_metric_cap": str(se["metric"]).capitalize(),
        "spectral_entropy_method_upper": str(mkw["spectral_entropy"]["method"]).upper(),
        "hurst_exponent_corr_word": "corrected" if hu["corrected"] else "uncorrected",
        "hurst_exponent_corr_short": "corr." if hu["corrected"] else "uncorr.",
        "kurtosis_type": "Fisher" if ku["fisher"] else "Pearson",
        "kurtosis_bias": "unbiased" if not ku["bias"] else "biased",
        **{
            f"{k}_norm": "normalised" if mkw[k]["normalize"] else "unnormalised"
            for k in ("perm_entropy", "svd_entropy", "lziv_complexity", "spectral_entropy")
        },
    }

    specs: list[tuple[str, str, str, Mapping[str, Any], Mapping[str, Any]]] = []
    bands = {str(k): (float(v[0]), float(v[1])) for k, v in b_raw["bands"].items()}
    bt = catalog_cfg["band_templates"]
    for pfx in ("log_abs", "rel", "abs"):
        for b, (lo, hi) in bands.items():
            rc = ctx | {"band": b, "bcap": b.capitalize()}
            rc |= {"hz_tex": f"{lo:g}--{hi:g}\\,Hz", "hz_plain": f"[{lo:g}, {hi:g}) Hz"}
            specs.append((f"{pfx}_{b}", fam_l["bands"], pfx, bt[pfx], rc))
    cfg_r = [tuple(map(str, p)) for p in b_raw["ratio_pairs"]]
    first_r = [tuple(map(str, p)) for p in catalog_cfg["ratio_first"]]
    for nb, db in [p for p in first_r if p in cfg_r] + [p for p in cfg_r if p not in first_r]:
        (nl, nh), (dl, dh) = bands[nb], bands[db]
        rc = ctx | {"num": nb, "den": db, "num_cap": nb.capitalize()}
        rc |= {"num_hz": f"[{nl:g}, {nh:g}) Hz", "den_hz": f"[{dl:g}, {dh:g}) Hz"}
        rc |= {"num_hz_tex": f"{nl:g}--{nh:g}\\,Hz", "den_hz_tex": f"{dl:g}--{dh:g}\\,Hz"}
        specs.append((f"agg_ratio_{nb}_{db}", fam_l["bands"], "ratio", bt["ratio"], rc))
    for fk, sk in (("parametric", "parametric_specs"), ("complexity", "complexity_specs")):
        specs.extend((str(s["code"]), fam_l[fk], str(s["sub"]), s, ctx) for s in catalog_cfg[sk])

    rows = []
    for code, fam, sc, sp, mp in specs:
        plain = _render(sp["plain"], mp)
        tn = plain if sp.get("tex_name") is None else _render(sp["tex_name"], mp)
        d, pr, td, tp = (_render(sp[k], mp) for k in ("defn", "params", "tex_defn", "tex_params"))
        rows.append((code, fam, sc, sub_l[sc], plain, d, pr, str(sp["level"]), tn, td, tp))

    df = pd.DataFrame(rows, columns=_ALL_COLS)
    df.insert(0, "order", range(1, len(df) + 1))
    ov = df["code_name"].map(labels["winning_name_overrides"])
    df["winning_plain_name"] = df["plain_name"].where(ov.isna(), ov)
    if fits_parquet is not None:
        fits = read_table(Path(fits_parquet).expanduser(), drop_all_empty=False)
        reps = (
            fits.loc[fits["analysis_mode"] == "descriptor"]
            .groupby("unit_name")["representation"]
            .apply(lambda s: frozenset(s.dropna().astype(str)))
        )
        if set(reps.index) != set(df["code_name"]):
            raise ValueError(
                f"Fits mismatch catalog: {sorted(set(reps.index) ^ set(df['code_name']))}"
            )
        df["level"] = df["code_name"].map(lambda c: _REP_LVL[reps[c]])
    df.attrs["group_headers_tex"] = {
        k: _render(v, ctx) for k, v in catalog_cfg["group_headers_tex"].items()
    }
    return df


def load_descriptor_label_maps(
    *, descriptors_yaml: Path, catalog_cfg: Mapping[str, Any], labels: Mapping[str, Any]
) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(descriptor_code -> label, subfamily_code -> label)`` maps."""
    df = build_descriptor_catalog(descriptors_yaml, catalog_cfg=catalog_cfg, labels=labels)
    if df["code_name"].duplicated().any():
        raise ValueError("Duplicate descriptor key(s) in 'code_name'.")
    return (
        dict(zip(df["code_name"].astype(str), df["winning_plain_name"].astype(str), strict=True)),
        dict(zip(df["subfamily_code"].astype(str), df["subfamily_label"].astype(str), strict=True)),
    )


def parse_winning_analysis(
    analysis_code: str,
    desc_map: Mapping[str, str],
    subfam_map: Mapping[str, str],
    labels: Mapping[str, Any],
) -> dict[str, str]:
    """Decode a 7-part pipe-delimited ``analysis_key`` into human-readable YAML labels."""
    cleaning, level, kind, item, sel_mode, red_mode, model = str(analysis_code).split("|")
    kind_base, pca = str(labels["kind"][kind]), ""
    if kind == "flat":
        if red_mode != "all_dimensions":
            pca = "PCA 95%" if red_mode == "pca_0.95" else f"PCA {red_mode.removeprefix('pca_')}"
        desc_lbl = f"All descriptors ({pca})" if pca else "All descriptors"
    elif kind == "subfamily":
        desc_lbl = str(subfam_map[item])
    elif kind == "descriptor":
        desc_lbl = str(desc_map[item])
    else:
        desc_lbl = f"Electrode {item}"
    sfs = sel_mode == "sfs"
    kd = f"{kind_base} (forward selection)" if sfs else kind_base
    kb = f"{kind_base}, forward selection" if sfs else kind_base
    lc = f"{labels['level_prefix'][level]}; {labels['cleaning_short'][cleaning]}"
    return {
        "winning_descriptors": desc_lbl,
        "winning_descriptors_kind": f"All descriptors ({kb}, {pca})"
        if pca
        else f"{desc_lbl} ({kb})",
        "winning_level": str(labels["level"][level]),
        "winning_cleaning": str(labels["cleaning"][cleaning]),
        "winning_level_cleaning": lc,
        "winning_kind": kd,
        "winning_model": str(labels["model"][model]),
        "winning_model_tex": str(labels["model_tex"][model]),
    }
