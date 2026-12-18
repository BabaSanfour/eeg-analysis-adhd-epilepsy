"""Canonical catalog of all 46 EEG descriptors driven by YAML configs and optional fits."""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from coco_pipe.descriptors.configs import BandDescriptorConfig
from coco_pipe.io import read_table

from eeg_adhd_epilepsy.io.report_paths import resolve_report_path
from eeg_adhd_epilepsy.utils.artifacts import require_columns, require_key, write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = [
    "CSV_COLUMNS",
    "build_descriptor_catalog",
    "group_headers_tex",
    "load_descriptor_label_maps",
    "main",
    "parse_winning_analysis",
]

CSV_COLUMNS = (
    "order",
    "code_name",
    "family",
    "subfamily_code",
    "subfamily_label",
    "plain_name",
    "definition",
    "parameters",
    "level",
)
_ALL_COLUMNS = (*CSV_COLUMNS[1:], "tex_name", "tex_definition", "tex_parameters")
_LEVEL_BY_REP = {
    frozenset({"epoch"}): "Window",
    frozenset({"recording"}): "Recording",
    frozenset({"epoch", "recording"}): "Both",
}
_PACKAGE_DISTRIBUTIONS: tuple[tuple[str, str], ...] = (
    ("ver_mne", "mne"),
    ("ver_specparam", "specparam"),
    ("ver_antropy", "antropy"),
    ("ver_neurokit2", "neurokit2"),
    ("ver_scipy", "scipy"),
    ("ver_numpy", "numpy"),
    ("ver_coco_pipe", "coco-pipe"),
)


def _num(val: float) -> int | float:
    return int(val) if float(val).is_integer() else float(val)


def _pct(fraction: float) -> int:
    return int(round(float(fraction) * 100))


def _hz(lo: float, hi: float, style: str = "plain") -> str:
    lo_n, hi_n = _num(lo), _num(hi)
    if style == "tex":
        return f"{lo_n}--{hi_n}\\,Hz"
    if style == "dash":
        return f"{lo_n}-{hi_n} Hz"
    return f"[{lo_n}, {hi_n}) Hz"


def _render(template: str, ctx: Mapping[str, Any]) -> str:
    def _sub(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            return match.group(0)
        key, _, spec = match.group(2).partition(":")
        if key not in ctx:
            raise KeyError(f"Missing template placeholder {key!r} for {template!r}.")
        return format(ctx[key], spec)

    return re.sub(r"(\\[A-Za-z]+)?\{([A-Za-z_]\w*(?::[^}]+)?)\}", _sub, str(template))


def _installed_versions(versions: Mapping[str, str] | None = None) -> dict[str, str]:
    out = {key: importlib_metadata.version(dist) for key, dist in _PACKAGE_DISTRIBUTIONS}
    if versions is not None:
        out.update({str(k): str(v) for k, v in versions.items()})
    return out


def _context(
    desc_cfg: Mapping[str, Any],
    cat_cfg: Mapping[str, Any],
    *,
    versions: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    families = require_key(desc_cfg, "families", "descriptors.yaml")
    bands_raw = require_key(families, "bands", "descriptors.yaml[families]")
    param_cfg = require_key(families, "parametric", "descriptors.yaml[families]")
    comp_cfg = require_key(families, "complexity", "descriptors.yaml[families]")

    band_model = BandDescriptorConfig(**bands_raw)
    band_seg = float(band_model.welch_segment_length)
    band_ovl = float(band_model.welch_overlap)
    alpha_bounds = tuple(float(v) for v in require_key(bands_raw["bands"], "alpha", "bands"))
    freq_range = param_cfg["freq_range"]
    peak_widths = param_cfg["peak_width_limits"]
    bandpass = comp_cfg["bandpass"]
    measure_kwargs = comp_cfg["measure_kwargs"]
    se_kw = measure_kwargs["sample_entropy"]
    tol = se_kw["tolerance"]
    se_r = (
        float(tol)
        if tol is not None
        else float(require_key(cat_cfg, "sample_entropy_default_r_sd", "descriptor_catalog"))
    )
    kurt_kw = measure_kwargs["kurtosis"]
    hurst_kw = measure_kwargs["hurst_exponent"]

    return {
        **_installed_versions(versions),
        **{f"{measure}_{k}": v for measure, kw in measure_kwargs.items() for k, v in kw.items()},
        "window_s": _num(float(require_key(cat_cfg, "window_seconds", "descriptor_catalog"))),
        "band_fmin": _num(float(bands_raw["fmin"])),
        "band_fmax": _num(float(bands_raw["fmax"])),
        "band_welch_seg": _num(band_seg),
        "band_df": _num(1.0 / band_seg),
        "band_welch_ovl": _pct(band_ovl),
        "alpha_hz_tex": _hz(alpha_bounds[0], alpha_bounds[1], "tex"),
        "alpha_hz_plain": _hz(alpha_bounds[0], alpha_bounds[1], "plain"),
        "alpha_hz_dash": _hz(alpha_bounds[0], alpha_bounds[1], "dash"),
        "param_welch_seg": _num(float(param_cfg["welch_segment_length"])),
        "param_welch_ovl": _pct(float(param_cfg["welch_overlap"])),
        "param_fmin": _num(float(freq_range[0])),
        "param_fmax": _num(float(freq_range[1])),
        "param_pw_lo": _num(float(peak_widths[0])),
        "param_pw_hi": _num(float(peak_widths[1])),
        "param_max_peaks": int(param_cfg["max_n_peaks"]),
        "param_min_h": float(param_cfg["min_peak_height"]),
        "param_ap_mode": str(param_cfg["aperiodic_mode"]),
        "comp_fmin": _num(float(bandpass[0])),
        "comp_fmax": _num(float(bandpass[1])),
        "sample_entropy_r": _num(se_r),
        "sample_entropy_metric_cap": str(se_kw["metric"]).capitalize(),
        "perm_entropy_norm": "normalised"
        if measure_kwargs["perm_entropy"]["normalize"]
        else "unnormalised",
        "svd_entropy_norm": "normalised"
        if measure_kwargs["svd_entropy"]["normalize"]
        else "unnormalised",
        "lziv_complexity_norm": "normalised"
        if measure_kwargs["lziv_complexity"]["normalize"]
        else "unnormalised",
        "spectral_entropy_method_upper": str(measure_kwargs["spectral_entropy"]["method"]).upper(),
        "spectral_entropy_norm": (
            "normalised" if measure_kwargs["spectral_entropy"]["normalize"] else "unnormalised"
        ),
        "hurst_exponent_corr_word": "corrected" if hurst_kw["corrected"] else "uncorrected",
        "hurst_exponent_corr_short": "corr." if hurst_kw["corrected"] else "uncorr.",
        "kurtosis_type": "Fisher" if kurt_kw["fisher"] else "Pearson",
        "kurtosis_type_lower": "fisher" if kurt_kw["fisher"] else "pearson",
        "kurtosis_bias": "unbiased" if not kurt_kw["bias"] else "biased",
    }


def _row(
    code: str,
    family: str,
    subfamily_code: str,
    subfamily_label: str,
    spec: Mapping[str, Any],
    ctx: Mapping[str, Any],
) -> tuple[Any, ...]:
    plain = _render(require_key(spec, "plain", f"spec[{code}]"), ctx)
    defn = _render(require_key(spec, "defn", f"spec[{code}]"), ctx)
    params = _render(require_key(spec, "params", f"spec[{code}]"), ctx)
    tex_defn = _render(require_key(spec, "tex_defn", f"spec[{code}]"), ctx)
    tex_params = _render(require_key(spec, "tex_params", f"spec[{code}]"), ctx)
    level = str(require_key(spec, "level", f"spec[{code}]"))
    raw_tex_name = spec.get("tex_name")
    tex_name = plain if raw_tex_name is None else _render(raw_tex_name, ctx)
    return (
        code,
        family,
        subfamily_code,
        subfamily_label,
        plain,
        defn,
        params,
        level,
        tex_name,
        tex_defn,
        tex_params,
    )


def group_headers_tex(
    descriptors_yaml: Path,
    catalog_cfg: Mapping[str, Any],
    *,
    versions: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Render LaTeX subfamily group headers from YAML templates and ``descriptors.yaml``."""
    desc_cfg = load_yaml_config(descriptors_yaml)
    ctx = _context(desc_cfg, catalog_cfg, versions=versions)
    headers = require_key(catalog_cfg, "group_headers_tex", "descriptor_catalog")
    return {k: _render(v, ctx) for k, v in headers.items()}


def build_descriptor_catalog(
    descriptors_yaml: Path,
    *,
    catalog_cfg: Mapping[str, Any],
    labels: Mapping[str, Any],
    fits_parquet: Path | None = None,
    versions: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Build the 46-row descriptor catalog from ``descriptors.yaml`` and report YAML templates."""
    desc_cfg = load_yaml_config(descriptors_yaml)
    fam_labels = require_key(labels, "families", "decoding_labels")
    subfam_labels = require_key(labels, "subfamilies", "decoding_labels")
    ctx = _context(desc_cfg, catalog_cfg, versions=versions)

    bands_cfg = desc_cfg["families"]["bands"]
    bands = {str(k): (float(v[0]), float(v[1])) for k, v in bands_cfg["bands"].items()}
    band_templates = require_key(catalog_cfg, "band_templates", "descriptor_catalog")
    rows: list[tuple[Any, ...]] = []

    for prefix in ("log_abs", "rel", "abs"):
        template = require_key(band_templates, prefix, "band_templates")
        for band, bounds in bands.items():
            row_ctx = {
                **ctx,
                "band": band,
                "bcap": band.capitalize(),
                "hz_tex": _hz(bounds[0], bounds[1], "tex"),
                "hz_plain": _hz(bounds[0], bounds[1], "plain"),
            }
            rows.append(
                _row(
                    f"{prefix}_{band}",
                    fam_labels["bands"],
                    prefix,
                    subfam_labels[prefix],
                    template,
                    row_ctx,
                )
            )

    cfg_ratios = [tuple(map(str, pair)) for pair in bands_cfg["ratio_pairs"]]
    first_pairs = [
        tuple(map(str, pair))
        for pair in require_key(catalog_cfg, "ratio_first", "descriptor_catalog")
    ]
    ratio_tmpl = require_key(band_templates, "ratio", "band_templates")
    ordered_ratios = [p for p in first_pairs if p in cfg_ratios] + [
        p for p in cfg_ratios if p not in first_pairs
    ]
    for num, den in ordered_ratios:
        num_bounds, den_bounds = bands[num], bands[den]
        row_ctx = {
            **ctx,
            "num": num,
            "den": den,
            "num_cap": num.capitalize(),
            "num_hz": _hz(num_bounds[0], num_bounds[1], "plain"),
            "den_hz": _hz(den_bounds[0], den_bounds[1], "plain"),
            "num_hz_tex": _hz(num_bounds[0], num_bounds[1], "tex"),
            "den_hz_tex": _hz(den_bounds[0], den_bounds[1], "tex"),
        }
        rows.append(
            _row(
                f"agg_ratio_{num}_{den}",
                fam_labels["bands"],
                "ratio",
                subfam_labels["ratio"],
                ratio_tmpl,
                row_ctx,
            )
        )

    for family_key, spec_key in (
        ("parametric", "parametric_specs"),
        ("complexity", "complexity_specs"),
    ):
        for spec in require_key(catalog_cfg, spec_key, "descriptor_catalog"):
            sub_code = str(require_key(spec, "sub", spec_key))
            code = str(require_key(spec, "code", spec_key))
            rows.append(
                _row(code, fam_labels[family_key], sub_code, subfam_labels[sub_code], spec, ctx)
            )

    df = pd.DataFrame(rows, columns=_ALL_COLUMNS)
    df.insert(0, "order", range(1, len(df) + 1))
    overrides = require_key(labels, "winning_name_overrides", "decoding_labels")
    overridden = df["code_name"].map(overrides)
    df["winning_plain_name"] = df["plain_name"].where(overridden.isna(), overridden)
    if fits_parquet is not None:
        fits_path = Path(fits_parquet).expanduser()
        fits = read_table(fits_path, drop_all_empty=False)
        require_columns(fits, ("analysis_mode", "unit_name", "representation"), str(fits_path))
        desc_fits = fits.loc[fits["analysis_mode"] == "descriptor"]
        reps = desc_fits.groupby("unit_name")["representation"].apply(
            lambda series: frozenset(series.dropna().astype(str))
        )
        if set(reps.index) != set(df["code_name"]):
            diff = sorted(set(reps.index) ^ set(df["code_name"]))
            raise ValueError(f"Fits mismatch catalog: {diff}")
        df["level"] = df["code_name"].map(lambda code: _LEVEL_BY_REP[reps[code]])
    return df


def load_descriptor_label_maps(
    *,
    feature_names_csv: Path | None = None,
    descriptors_yaml: Path | None = None,
    catalog_cfg: Mapping[str, Any] | None = None,
    labels: Mapping[str, Any] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(descriptor_code -> label, subfamily_code -> label)`` maps."""
    if feature_names_csv is not None:
        csv_path = Path(feature_names_csv).expanduser()
        df = read_table(csv_path, drop_all_empty=False)
        require_columns(
            df, ("code", "plain_name", "subfamily_code", "subfamily_label"), str(csv_path)
        )
        key_col, val_col = "code", "plain_name"
    else:
        if descriptors_yaml is None or catalog_cfg is None or labels is None:
            raise ValueError(
                "descriptors_yaml, catalog_cfg, and labels are required "
                "when feature_names_csv is None."
            )
        df = build_descriptor_catalog(descriptors_yaml, catalog_cfg=catalog_cfg, labels=labels)
        key_col, val_col = "code_name", "winning_plain_name"
    if int(df[key_col].duplicated().sum()):
        raise ValueError(f"Duplicate descriptor key(s) in {key_col!r}.")
    if df.groupby("subfamily_code")["subfamily_label"].nunique().gt(1).any():
        raise ValueError("Inconsistent subfamily_label for subfamily_code.")
    return (
        dict(zip(df[key_col].astype(str), df[val_col].astype(str), strict=True)),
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
    pca_label = ""
    if kind == "flat":
        if red_mode != "all_dimensions":
            pca_label = (
                "PCA 95%" if red_mode == "pca_0.95" else f"PCA {red_mode.removeprefix('pca_')}"
            )
        desc_label = f"All descriptors ({pca_label})" if pca_label else "All descriptors"
    elif kind == "subfamily":
        desc_label = str(subfam_map[item])
    elif kind == "descriptor":
        desc_label = str(desc_map[item])
    elif kind == "sensor":
        desc_label = f"Electrode {item}"
    else:
        raise ValueError(f"Unknown analysis kind {kind!r} in {analysis_code!r}.")

    kind_base = str(labels["kind"][kind])
    kind_display, kind_bracket = (
        (f"{kind_base} (forward selection)", f"{kind_base}, forward selection")
        if sel_mode == "sfs"
        else (kind_base, kind_base)
    )
    winning_desc_kind = (
        f"All descriptors ({kind_bracket}, {pca_label})"
        if pca_label
        else f"{desc_label} ({kind_bracket})"
    )
    return {
        "winning_descriptors": desc_label,
        "winning_descriptors_kind": winning_desc_kind,
        "winning_level": str(labels["level"][level]),
        "winning_cleaning": str(labels["cleaning"][cleaning]),
        "winning_level_cleaning": (
            f"{labels['level_prefix'][level]}; {labels['cleaning_short'][cleaning]}"
        ),
        "winning_kind": kind_display,
        "winning_model": str(labels["model"][model]),
        "winning_model_tex": str(labels["model_tex"][model]),
    }


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point to build and write the verified descriptor catalog table."""
    parser = argparse.ArgumentParser(description="Build verified EEG descriptor catalog table.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fits-parquet", type=Path, default=None)
    parser.add_argument("--descriptors-yaml", type=Path, default=None)
    parser.add_argument("--labels-yaml", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg_path = Path(args.config).expanduser().resolve()
    cat_cfg = load_yaml_config(cfg_path)
    cfg_paths = require_key(cat_cfg, "paths", str(cfg_path))
    desc_path = (
        Path(args.descriptors_yaml).expanduser().resolve()
        if args.descriptors_yaml is not None
        else resolve_report_path(
            cfg_path.parent, require_key(cfg_paths, "descriptors_yaml", f"{cfg_path}[paths]")
        )
    )
    labels_path = (
        Path(args.labels_yaml).expanduser().resolve()
        if args.labels_yaml is not None
        else resolve_report_path(
            cfg_path.parent, require_key(cfg_paths, "labels", f"{cfg_path}[paths]")
        )
    )
    labels = load_yaml_config(labels_path)
    df = build_descriptor_catalog(
        desc_path,
        catalog_cfg=cat_cfg,
        labels=labels,
        fits_parquet=args.fits_parquet,
    )
    return write_table(df[list(CSV_COLUMNS)], Path(args.output).expanduser().resolve())


def cli() -> None:
    """Console entry point registered as ``eeg-descriptor-catalog``."""
    main()


if __name__ == "__main__":
    cli()
