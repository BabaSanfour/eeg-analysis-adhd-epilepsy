"""Canonical catalog of all 46 EEG descriptors grounded in config, code, and fits."""

from __future__ import annotations

import argparse
import importlib.metadata as md
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from coco_pipe.io import read_table

from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = [
    "CSV_COLUMNS",
    "DEFAULT_WINDOW_SECONDS",
    "build_descriptor_catalog",
    "group_headers_tex",
    "load_descriptor_label_maps",
    "main",
    "parse_winning_analysis",
]

DEFAULT_WINDOW_SECONDS = 10

CSV_COLUMNS: tuple[str, ...] = (
    "order",
    "code_name",
    "family",
    "subfamily_code",
    "subfamily_label",
    "plain_name",
    "definition",
    "parameters",
    "level",
    "library_version",
    "source_code_file_line",
)

_BAND_FAMILY = "Frequency-band power & ratios"
_PARAM_FAMILY = "Aperiodic & alpha peak"
_COMP_FAMILY = "Signal complexity & dynamics"

_RATIO_PAIRS: tuple[tuple[str, str], ...] = (
    ("theta", "beta"),
    ("delta", "theta"),
    ("delta", "alpha"),
    ("delta", "beta"),
    ("delta", "gamma"),
    ("theta", "alpha"),
    ("theta", "gamma"),
    ("alpha", "beta"),
    ("alpha", "gamma"),
    ("beta", "gamma"),
)

_SUBFAMILY_LABELS: dict[str, str] = {
    "log_abs": "Band power (log)",
    "rel": "Relative band power",
    "abs": "Band power (linear)",
    "ratio": "Band power ratios",
    "aperiodic": "Aperiodic background",
    "peaks": "Alpha peak",
    "fit_quality": "Spectrum fit quality",
    "entropy": "Signal entropy",
    "fractal_complexity": "Fractal & sequence complexity",
    "signal_dynamics": "Waveform dynamics",
}

_WINNING_NAME_OVERRIDES: dict[str, str] = {
    "zero_crossings": "Zero-crossing rate",
}

_CLEANING_MAP = {
    "base": "all windows, 45 Hz",
    "baserejected": "artefacts removed, 45 Hz",
    "base_30hz": "all windows, 30 Hz",
    "baserejected_30hz": "artefacts removed, 30 Hz",
}
_CLEANING_SHORT_MAP = {
    "base": "all, 45 Hz",
    "baserejected": "artefacts removed, 45 Hz",
    "base_30hz": "all, 30 Hz",
    "baserejected_30hz": "artefacts removed, 30 Hz",
}
_LEVEL_MAP = {"epoch": "window", "recording": "recording"}
_LEVEL_PREFIX = {"epoch": "windows", "recording": "recording"}
_KIND_BASE_MAP = {
    "flat": "all features",
    "subfamily": "one feature group",
    "sensor": "one electrode",
    "descriptor": "one feature type",
}
_EXPECTED_TYPES = {
    "all features": "all_descriptors",
    "one feature group": "one_family",
    "one electrode": "one_electrode",
    "one feature type": "one_feature",
}
_MODEL_MAP = {
    "logreg": "logistic regression",
    "random_forest": "random forest",
}


def _pkg_version(name: str) -> str:
    return md.version(name)


def _installed_versions() -> dict[str, str]:
    return {
        "mne": _pkg_version("mne"),
        "specparam": _pkg_version("specparam"),
        "antropy": _pkg_version("antropy"),
        "neurokit2": _pkg_version("neurokit2"),
        "scipy": _pkg_version("scipy"),
        "numpy": _pkg_version("numpy"),
        "coco_pipe": _pkg_version("coco-pipe"),
    }


def _level_from_representations(reps: Sequence[str]) -> str:
    rep_set = set(reps)
    if rep_set == {"epoch"}:
        return "Window"
    if rep_set == {"recording"}:
        return "Recording"
    if rep_set == {"epoch", "recording"}:
        return "Both"
    raise ValueError(f"Unexpected representations: {list(reps)}")


def _fmt_hz(low: float, high: float) -> str:
    lo = int(low) if float(low).is_integer() else low
    hi = int(high) if float(high).is_integer() else high
    return f"{lo}--{hi}\\,Hz"


def _fmt_hz_plain(low: float, high: float) -> str:
    lo = int(low) if float(low).is_integer() else low
    hi = int(high) if float(high).is_integer() else high
    return f"[{lo}, {hi}) Hz"


def _find_yaml_lines(yaml_text: str) -> dict[str, int]:
    """Locate canonical line numbers for keys inside ``configs/descriptors.yaml``."""
    found: dict[str, int] = {}
    for idx, line in enumerate(yaml_text.splitlines(), start=1):
        stripped = line.strip()
        if m := re.match(r"^(delta|theta|alpha|beta|gamma):\s*\[", stripped):
            found[f"band_{m.group(1)}"] = idx
        elif m := re.match(r"^-\s*\[(\w+),\s*(\w+)\]", stripped):
            found[f"ratio_{m.group(1)}_{m.group(2)}"] = idx
        elif m := re.match(r"^-\s*(absolute_power|log_absolute_power|relative_power)$", stripped):
            found[f"out_{m.group(1)}"] = idx
        elif m := re.match(r"^-\s*([a-z_]+)$", stripped):
            found.setdefault(f"measure_{m.group(1)}", idx)
        elif m := re.match(r"^([a-z_]+):\s*\{", stripped):
            found[f"kw_{m.group(1)}"] = idx
    return found


def _validate_descriptor_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Validate critical ``descriptors.yaml`` settings and return parsed summary fields."""
    families = cfg["families"]
    bands_cfg = families["bands"]
    param_cfg = families["parametric"]
    comp_cfg = families["complexity"]

    bands: dict[str, tuple[float, float]] = {
        str(k): (float(v[0]), float(v[1])) for k, v in bands_cfg["bands"].items()
    }
    expected_bands = {
        "delta": (1.0, 4.0),
        "theta": (4.0, 8.0),
        "alpha": (8.0, 13.0),
        "beta": (13.0, 30.0),
        "gamma": (30.0, 45.0),
    }
    if bands != expected_bands:
        raise ValueError(f"Unexpected bands in descriptors.yaml: {bands}")

    band_fmin = float(bands_cfg["fmin"])
    band_fmax = float(bands_cfg["fmax"])
    band_welch_seg = float(bands_cfg.get("welch_segment_length", 2.0))
    band_welch_ovl = int(round(float(bands_cfg.get("welch_overlap", 0.5)) * 100))
    if (band_fmin, band_fmax) != (1.0, 45.0) or (band_welch_seg, band_welch_ovl) != (2.0, 50):
        raise ValueError("Unexpected band Welch configuration in descriptors.yaml.")

    param_welch_seg = float(param_cfg["welch_segment_length"])
    param_welch_ovl = int(round(float(param_cfg["welch_overlap"]) * 100))
    param_fr = tuple(float(x) for x in param_cfg["freq_range"])
    param_pwl = tuple(float(x) for x in param_cfg["peak_width_limits"])
    param_max_peaks = int(param_cfg["max_n_peaks"])
    param_min_h = float(param_cfg["min_peak_height"])
    param_ap_mode = str(param_cfg["aperiodic_mode"])
    if (
        (param_welch_seg, param_welch_ovl) != (1.0, 50)
        or param_fr != (3.0, 40.0)
        or param_pwl != (2.0, 8.0)
        or param_max_peaks != 6
        or abs(param_min_h - 0.10) >= 1e-9
        or param_ap_mode != "fixed"
    ):
        raise ValueError("Unexpected parametric SpecParam configuration in descriptors.yaml.")

    comp_bp = tuple(float(x) for x in comp_cfg["bandpass"])
    comp_kw: dict[str, dict[str, Any]] = comp_cfg["measure_kwargs"]
    if comp_bp != (1.0, 45.0):
        raise ValueError(f"Unexpected complexity bandpass in descriptors.yaml: {comp_bp}")

    expected_comp_kw = {
        "sample_entropy": {"order": 2, "tolerance": None, "metric": "chebyshev"},
        "perm_entropy": {"order": 3, "delay": 1, "normalize": True},
        "spectral_entropy": {"method": "fft", "normalize": True},
        "svd_entropy": {"order": 3, "delay": 1, "normalize": True},
        "dispersion_entropy": {"delay": 1, "dimension": 3, "c": 6, "symbolize": "NCDF"},
        "higuchi_fd": {"kmax": 10},
        "hurst_exponent": {"scale": "default", "corrected": True},
        "lziv_complexity": {"normalize": True},
        "kurtosis": {"fisher": True, "bias": False},
    }
    for key, exp in expected_comp_kw.items():
        if comp_kw.get(key) != exp:
            raise ValueError(f"Unexpected complexity kwargs for {key!r}: {comp_kw.get(key)!r}")

    return {"bands": bands, "comp_kw": comp_kw}


def group_headers_tex(versions: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return LaTeX group header lines parameterised by active library versions."""
    ver = dict(_installed_versions() if versions is None else versions)
    v_mne = ver["mne"]
    v_spec = ver["specparam"]
    v_coco = ver["coco_pipe"]
    return {
        "log_abs": (
            f"\\textbf{{Band power (log)}} "
            f"{{\\normalfont(10\\,s windows; Welch 2\\,s, 50\\% overlap; MNE {v_mne}; "
            "recording: mean \\& IQR)}"
        ),
        "rel": (
            f"\\textbf{{Relative band power}} "
            f"{{\\normalfont(10\\,s windows; Welch 2\\,s, 50\\% overlap; 1--45\\,Hz total; "
            f"MNE {v_mne}; rec.: mean \\& IQR)}}"
        ),
        "abs": (
            f"\\textbf{{Band power (linear)}} "
            f"{{\\normalfont(10\\,s windows; Welch 2\\,s, 50\\% overlap; MNE {v_mne}; "
            "window level only)}"
        ),
        "ratio": (
            f"\\textbf{{Band power ratios}} "
            f"{{\\normalfont(ratio of recording-mean linear powers; Welch 2\\,s, 50\\% overlap; "
            f"MNE {v_mne}, coco-pipe {v_coco})}}"
        ),
        "aperiodic": (
            f"\\textbf{{Aperiodic background}} "
            f"{{\\normalfont(10\\,s windows; Welch 1\\,s, 50\\% overlap; SpecParam {v_spec}, "
            "3--40\\,Hz, fixed; rec.: mean \\& IQR)}"
        ),
        "peaks": (
            f"\\textbf{{Alpha peak}} "
            f"{{\\normalfont(10\\,s windows; SpecParam {v_spec}, 3--40\\,Hz, $\\le$6 peaks, "
            "width 2--8\\,Hz, min height 0.10; rec.: mean \\& IQR)}"
        ),
        "fit_quality": (
            f"\\textbf{{Spectrum fit quality}} "
            f"{{\\normalfont(10\\,s windows; SpecParam {v_spec}, 3--40\\,Hz, fixed mode; "
            "rec.: mean \\& IQR)}"
        ),
        "entropy": (
            f"\\textbf{{Signal entropy}} "
            f"{{\\normalfont(10\\,s windows; mean-centred, 1--45\\,Hz band-pass, MNE {v_mne}; "
            "recording: mean \\& MAD)}"
        ),
        "fractal_complexity": (
            f"\\textbf{{Fractal \\& sequence complexity}} "
            f"{{\\normalfont(10\\,s windows; mean-centred, 1--45\\,Hz band-pass, MNE {v_mne}; "
            "rec.: mean \\& MAD)}"
        ),
        "signal_dynamics": (
            f"\\textbf{{Waveform dynamics}} "
            f"{{\\normalfont(10\\,s windows; mean-centred, 1--45\\,Hz band-pass, MNE {v_mne}; "
            "recording: mean \\& MAD)}"
        ),
    }


def _build_band_specs(
    bands: Mapping[str, tuple[float, float]],
    ver: Mapping[str, str],
    yline: Mapping[str, int],
) -> list[dict[str, Any]]:
    v_mne, v_coco = ver["mne"], ver["coco_pipe"]
    rows: list[dict[str, Any]] = []
    specs_by_sub = (
        ("log_abs", _SUBFAMILY_LABELS["log_abs"], "Both", "out_log_absolute_power"),
        ("rel", _SUBFAMILY_LABELS["rel"], "Both", "out_relative_power"),
        ("abs", _SUBFAMILY_LABELS["abs"], "Window", "out_absolute_power"),
    )
    order = 0
    for prefix, sub_label, default_level, out_key in specs_by_sub:
        for bname, (lo, hi) in bands.items():
            order += 1
            bcap = bname.capitalize()
            hz_tex, hz_plain = _fmt_hz(lo, hi), _fmt_hz_plain(lo, hi)
            bline = yline.get(f"band_{bname}", 0)
            oline = yline.get(out_key, 0)
            if prefix == "log_abs":
                entry = {
                    "plain_name": f"{bcap} power (log)",
                    "tex_name": f"{bcap} power (log)",
                    "definition": f"Base-10 log absolute power in the {bname} band",
                    "tex_definition": f"Log$_{{10}}$ absolute power in the {bname} band",
                    "parameters": (
                        f"10 s non-overlapping windows; Welch PSD (2 s segments, 50% overlap, "
                        f"0.5 Hz resolution); band {hz_plain}, sum(PSD)*df, log10; "
                        f"recording: mean & IQR; MNE {v_mne}, coco-pipe {v_coco}"
                    ),
                    "tex_parameters": (
                        f"{hz_tex}; $\\log_{{10}}(\\sum\\text{{PSD}}\\cdot\\Delta f)$, "
                        "$\\Delta f=0.5$\\,Hz"
                    ),
                    "source_code_file_line": (
                        f"configs/descriptors.yaml:{bline},{oline}; "
                        "eeg_adhd_epilepsy/preproc/epochs.py; "
                        "coco_pipe.descriptors.extractors.spectral"
                    ),
                }
            elif prefix == "rel":
                entry = {
                    "plain_name": f"Relative {bname} power",
                    "tex_name": f"Relative {bname} power",
                    "definition": f"Share of 1-45 Hz total power in the {bname} band",
                    "tex_definition": f"Share of 1--45\\,Hz power in the {bname} band",
                    "parameters": (
                        f"10 s non-overlapping windows; Welch PSD (2 s segments, 50% overlap, "
                        f"0.5 Hz resolution); band {hz_plain} divided by [1, 45) Hz power; "
                        f"recording: mean & IQR; MNE {v_mne}, coco-pipe {v_coco}"
                    ),
                    "tex_parameters": f"{hz_tex} / 1--45\\,Hz; Welch PSD ($\\Delta f=0.5$\\,Hz)",
                    "source_code_file_line": (
                        f"configs/descriptors.yaml:{bline},{oline}; "
                        "eeg_adhd_epilepsy/preproc/epochs.py; "
                        "coco_pipe.descriptors.extractors.spectral"
                    ),
                }
            else:
                entry = {
                    "plain_name": f"{bcap} power (linear)",
                    "tex_name": f"{bcap} power (linear)",
                    "definition": f"Linear absolute power in the {bname} band",
                    "tex_definition": f"Linear absolute power in the {bname} band",
                    "parameters": (
                        f"10 s non-overlapping windows; Welch PSD (2 s segments, 50% overlap, "
                        f"0.5 Hz resolution); band {hz_plain}, sum(PSD)*df; "
                        f"excluded from recording aggregation (exclude_prefixes: band_abs_); "
                        f"MNE {v_mne}, coco-pipe {v_coco}"
                    ),
                    "tex_parameters": (
                        f"{hz_tex}; $\\sum\\text{{PSD}}\\cdot\\Delta f$, $\\Delta f=0.5$\\,Hz"
                    ),
                    "source_code_file_line": (
                        f"configs/descriptors.yaml:{bline},{oline}; "
                        "eeg_adhd_epilepsy/preproc/epochs.py; "
                        "coco_pipe.descriptors.extractors.spectral"
                    ),
                }
            rows.append(
                {
                    "order": order,
                    "code_name": f"{prefix}_{bname}",
                    "family": _BAND_FAMILY,
                    "subfamily_code": prefix,
                    "subfamily_label": sub_label,
                    "default_level": default_level,
                    "library_version": f"mne {v_mne}; coco-pipe {v_coco}",
                    **entry,
                }
            )
    for num, den in _RATIO_PAIRS:
        order += 1
        n_lo, n_hi = bands[num]
        d_lo, d_hi = bands[den]
        rline = yline.get(f"ratio_{num}_{den}", 0)
        rows.append(
            {
                "order": order,
                "code_name": f"agg_ratio_{num}_{den}",
                "family": _BAND_FAMILY,
                "subfamily_code": "ratio",
                "subfamily_label": _SUBFAMILY_LABELS["ratio"],
                "plain_name": f"{num.capitalize()}/{den} ratio",
                "tex_name": f"{num.capitalize()}/{den} ratio",
                "definition": f"Ratio of recording-mean {num} to {den} linear power",
                "tex_definition": f"Ratio of mean {num} to {den} linear power",
                "parameters": (
                    f"Ratio of recording-mean linear absolute band power: "
                    f"{_fmt_hz_plain(n_lo, n_hi)} / {_fmt_hz_plain(d_lo, d_hi)} "
                    f"(from 10 s windows, Welch 2 s, 50% overlap, floor 0); "
                    f"MNE {v_mne}, coco-pipe {v_coco}"
                ),
                "tex_parameters": (
                    f"{_fmt_hz(n_lo, n_hi)} / {_fmt_hz(d_lo, d_hi)}; mean linear power"
                ),
                "default_level": "Recording",
                "library_version": f"mne {v_mne}; coco-pipe {v_coco}",
                "source_code_file_line": (
                    f"configs/descriptors.yaml:{rline}; "
                    "eeg_adhd_epilepsy/analysis/utils/descriptor_shards.py; "
                    "coco_pipe.descriptors.tables"
                ),
            }
        )
    return rows


def _build_param_specs(ver: Mapping[str, str], start_order: int) -> list[dict[str, Any]]:
    v_mne, v_spec, v_coco = ver["mne"], ver["specparam"], ver["coco_pipe"]
    p_csv = (
        f"10 s non-overlapping windows; Welch PSD (1 s segments, 50% overlap, 1 Hz bins, "
        f"MNE {v_mne}); SpecParam {v_spec} (3-40 Hz, fixed aperiodic mode, "
        f"Gaussian peaks, width 2-8 Hz, max 6 peaks, min height 0.10, peak threshold 2.0 SD); "
        f"recording: mean & IQR"
    )
    lib = f"specparam {v_spec}; mne {v_mne}; coco-pipe {v_coco}"
    src = (
        "configs/descriptors.yaml; eeg_adhd_epilepsy/preproc/epochs.py; "
        "coco_pipe.descriptors.extractors.parametric"
    )
    items = [
        (
            "exponent",
            "aperiodic",
            "Aperiodic slope",
            "Aperiodic slope",
            "Steepness (exponent) of the 1/f aperiodic power decay",
            r"Steepness ($\chi$) of $1/f^{\chi}$ background decay",
            f"{p_csv}; aperiodic exponent",
            r"Fixed $1/f^{\chi}$ fit, 3--40\,Hz; Welch 1\,s",
            "Both",
        ),
        (
            "offset",
            "aperiodic",
            "Aperiodic offset",
            "Aperiodic offset",
            "Broadband log10 power intercept of the aperiodic fit",
            r"Broadband log$_{10}$ offset of $1/f^{\chi}$ fit",
            f"{p_csv}; aperiodic offset",
            r"Fixed $1/f^{\chi}$ fit, 3--40\,Hz; Welch 1\,s",
            "Both",
        ),
        (
            "alpha_peak_freq",
            "peaks",
            "Alpha peak frequency",
            "Alpha peak frequency",
            "Centre frequency of the tallest periodic peak in 8-13 Hz",
            r"Frequency of tallest peak in 8--13\,Hz",
            (
                f"{p_csv}; tallest peak in [8, 13) Hz; NaN when absent "
                "(exceeds 20% missingness prune at window level; retained at recording level)"
            ),
            r"8--13\,Hz; NaN if absent (pruned in windows)",
            "Recording",
        ),
        (
            "alpha_peak_power",
            "peaks",
            "Alpha peak height (periodic)",
            "Alpha peak height (periodic)",
            "Log10 power above the aperiodic fit for the tallest peak in 8-13 Hz",
            r"Log$_{10}$ height above aperiodic fit",
            (
                f"{p_csv}; tallest peak in [8, 13) Hz; NaN when absent "
                "(exceeds 20% missingness prune at window level; retained at recording level)"
            ),
            r"8--13\,Hz; NaN if absent (pruned in windows)",
            "Recording",
        ),
        (
            "alpha_peak_present",
            "peaks",
            "Alpha peak presence",
            "Alpha peak presence",
            "Indicator (0 or 1) of any fitted periodic peak in 8-13 Hz",
            r"Presence (0/1) of any peak in 8--13\,Hz",
            f"{p_csv}; [8, 13) Hz indicator (recording mean = detection rate)",
            r"8--13\,Hz; binary per window (mean = rate)",
            "Both",
        ),
        (
            "peak_count",
            "peaks",
            "Spectral peak count",
            "Spectral peak count",
            "Total number of fitted periodic peaks in 3-40 Hz",
            "Total number of fitted periodic peaks",
            f"{p_csv}; count of fitted peaks (0 to 6)",
            r"3--40\,Hz; capped at 6 peaks, min height 0.10",
            "Both",
        ),
        (
            "r_squared",
            "fit_quality",
            "Spectrum fit R-squared",
            "Spectrum fit $R^{2}$",
            "Variance of the log10 power spectrum explained by the parametric fit",
            r"Variance of log$_{10}$ PSD explained by model",
            f"{p_csv}; goodness-of-fit R^2 (gof_rsquared)",
            r"3--40\,Hz; SpecParam goodness-of-fit $R^{2}$",
            "Both",
        ),
        (
            "fit_error",
            "fit_quality",
            "Spectrum fit error",
            "Spectrum fit error",
            "Mean absolute error between observed and fitted log10 spectrum",
            r"Mean absolute error of fitted log$_{10}$ PSD",
            f"{p_csv}; mean absolute error in log10 power (error_mae)",
            r"3--40\,Hz; mean absolute error (log$_{10}$ power)",
            "Both",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for offset_idx, item in enumerate(items, start=start_order + 1):
        code, sub, plain, tname, defn, tdefn, par, tpar, dlev = item
        rows.append(
            {
                "order": offset_idx,
                "code_name": code,
                "family": _PARAM_FAMILY,
                "subfamily_code": sub,
                "subfamily_label": _SUBFAMILY_LABELS[sub],
                "plain_name": plain,
                "tex_name": tname,
                "definition": defn,
                "tex_definition": tdefn,
                "parameters": par,
                "tex_parameters": tpar,
                "default_level": dlev,
                "library_version": lib,
                "source_code_file_line": src,
            }
        )
    return rows


def _build_complexity_specs(
    ver: Mapping[str, str], yline: Mapping[str, int], start_order: int
) -> list[dict[str, Any]]:
    v_mne = ver["mne"]
    v_ant = ver["antropy"]
    v_nk = ver["neurokit2"]
    v_sci = ver["scipy"]
    v_np = ver["numpy"]
    v_coco = ver["coco_pipe"]
    c_csv = (
        f"10 s non-overlapping windows; mean-centred then 1-45 Hz band-pass filtered "
        f"(mne.filter.filter_data, MNE {v_mne}); recording: mean & MAD"
    )

    def _csrc(name: str) -> str:
        ln = yline.get(f"measure_{name}", 0)
        return (
            f"configs/descriptors.yaml:{ln}; eeg_adhd_epilepsy/preproc/epochs.py; "
            "coco_pipe.descriptors.extractors.complexity"
        )

    items = [
        (
            "sample_entropy",
            "entropy",
            "Sample entropy",
            "Sample entropy",
            "Unpredictability of repeating short amplitude patterns",
            "Unpredictability of amplitude patterns",
            f"{c_csv}; order=2, tolerance=0.2*SD, Chebyshev distance; AntroPy {v_ant}",
            f"$m=2$, $r=0.2$\\,SD, Chebyshev; AntroPy {v_ant}",
            f"antropy {v_ant}; mne {v_mne}; coco-pipe {v_coco}",
        ),
        (
            "perm_entropy",
            "entropy",
            "Permutation entropy",
            "Permutation entropy",
            "Diversity of short rank-order amplitude patterns",
            "Diversity of short rank-order patterns",
            f"{c_csv}; order=3, delay=1, normalised to [0, 1]; AntroPy {v_ant}",
            f"Order 3, delay 1, normalised; AntroPy {v_ant}",
            f"antropy {v_ant}; mne {v_mne}; coco-pipe {v_coco}",
        ),
        (
            "spectral_entropy",
            "entropy",
            "Spectral entropy",
            "Spectral entropy",
            "Shannon entropy (flatness) of the normalised power spectrum",
            "Flatness of the normalised power spectrum",
            f"{c_csv}; FFT periodogram, normalised to [0, 1]; AntroPy {v_ant}",
            f"FFT periodogram, normalised; AntroPy {v_ant}",
            f"antropy {v_ant}; mne {v_mne}; coco-pipe {v_coco}",
        ),
        (
            "svd_entropy",
            "entropy",
            "SVD entropy",
            "SVD entropy",
            "Effective dimensionality of the delay-embedded signal",
            "Effective dimensionality of embedded signal",
            f"{c_csv}; order=3, delay=1, normalised to [0, 1]; AntroPy {v_ant}",
            f"Order 3, delay 1, normalised; AntroPy {v_ant}",
            f"antropy {v_ant}; mne {v_mne}; coco-pipe {v_coco}",
        ),
        (
            "dispersion_entropy",
            "entropy",
            "Dispersion entropy",
            "Dispersion entropy",
            "Shannon entropy of symbolised amplitude-level dispersion patterns",
            "Entropy of symbolised amplitude patterns",
            (
                f"{c_csv}; dimension=3, delay=1, c=6 classes, NCDF symbolisation, "
                f"normalised; NeuroKit2 {v_nk}"
            ),
            f"$m=3$, delay 1, $c=6$, NCDF; NeuroKit2 {v_nk}",
            f"neurokit2 {v_nk}; mne {v_mne}; coco-pipe {v_coco}",
        ),
        (
            "higuchi_fd",
            "fractal_complexity",
            "Higuchi fractal dimension",
            "Higuchi fractal dimension",
            "Waveform roughness estimated from curve length across time scales",
            "Waveform roughness across time scales",
            f"{c_csv}; kmax=10; AntroPy {v_ant}",
            f"$k_{{\\max}}=10$; AntroPy {v_ant}",
            f"antropy {v_ant}; mne {v_mne}; coco-pipe {v_coco}",
        ),
        (
            "petrosian_fd",
            "fractal_complexity",
            "Petrosian fractal dimension",
            "Petrosian fractal dimension",
            "Waveform fractal complexity from first-derivative sign changes",
            "Fractal index from derivative sign changes",
            f"{c_csv}; default derivative zero-crossing formula; AntroPy {v_ant}",
            f"Derivative sign changes; AntroPy {v_ant}",
            f"antropy {v_ant}; mne {v_mne}; coco-pipe {v_coco}",
        ),
        (
            "hurst_exponent",
            "fractal_complexity",
            "Hurst exponent",
            "Hurst exponent",
            "Long-range persistence (self-similarity) of signal fluctuations",
            "Long-range persistence of fluctuations",
            (
                f"{c_csv}; rescaled range (R/S), default scales, "
                f"Anis-Lloyd-Peters corrected; NeuroKit2 {v_nk}"
            ),
            f"Rescaled range (R/S), corr.; NeuroKit2 {v_nk}",
            f"neurokit2 {v_nk}; mne {v_mne}; coco-pipe {v_coco}",
        ),
        (
            "lziv_complexity",
            "fractal_complexity",
            "Lempel-Ziv complexity",
            "Lempel-Ziv complexity",
            "Algorithmic compressibility of the median-binarised waveform",
            "Compressibility of median-binarised signal",
            (f"{c_csv}; binarised at signal > median, normalised by n/log2(n); AntroPy {v_ant}"),
            f"Median-binarised, normalised; AntroPy {v_ant}",
            f"antropy {v_ant}; mne {v_mne}; coco-pipe {v_coco}",
        ),
        (
            "hjorth_mobility",
            "signal_dynamics",
            "Hjorth mobility",
            "Hjorth mobility",
            "Mean frequency proxy: SD of first derivative over SD of signal",
            r"Mean frequency proxy ($\mathrm{SD}(x')/\mathrm{SD}(x)$)",
            f"{c_csv}; sf=None (samples^-1); AntroPy {v_ant}",
            f"Unscaled (samples$^{{-1}}$); AntroPy {v_ant}",
            f"antropy {v_ant}; mne {v_mne}; coco-pipe {v_coco}",
        ),
        (
            "hjorth_complexity",
            "signal_dynamics",
            "Hjorth complexity",
            "Hjorth complexity",
            "Bandwidth proxy: mobility of first derivative over signal mobility",
            r"Bandwidth proxy (mobility of $x'$ over $x$)",
            f"{c_csv}; dimensionless mobility ratio; AntroPy {v_ant}",
            f"Derivative mobility ratio; AntroPy {v_ant}",
            f"antropy {v_ant}; mne {v_mne}; coco-pipe {v_coco}",
        ),
        (
            "kurtosis",
            "signal_dynamics",
            "Signal kurtosis",
            "Signal kurtosis",
            "Tail heaviness and spikiness of the amplitude distribution",
            "Tail heaviness and spikiness of amplitudes",
            f"{c_csv}; Fisher excess kurtosis, unbiased (bias=False); SciPy {v_sci}",
            f"Excess (Fisher), unbiased; SciPy {v_sci}",
            f"scipy {v_sci}; mne {v_mne}; coco-pipe {v_coco}",
        ),
        (
            "zero_crossings",
            "signal_dynamics",
            "Zero crossings",
            "Zero crossings",
            "Count of zero-crossing sign changes in the 10 s window",
            r"Number of zero crossings per 10\,s window",
            f"{c_csv}; count of signbit changes per 10 s window; NumPy {v_np}",
            f"Sign changes after centring; NumPy {v_np}",
            f"numpy {v_np}; mne {v_mne}; coco-pipe {v_coco}",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for offset_idx, item in enumerate(items, start=start_order + 1):
        code, sub, plain, tname, defn, tdefn, par, tpar, lib = item
        rows.append(
            {
                "order": offset_idx,
                "code_name": code,
                "family": _COMP_FAMILY,
                "subfamily_code": sub,
                "subfamily_label": _SUBFAMILY_LABELS[sub],
                "plain_name": plain,
                "tex_name": tname,
                "definition": defn,
                "tex_definition": tdefn,
                "parameters": par,
                "tex_parameters": tpar,
                "default_level": "Both",
                "library_version": lib,
                "source_code_file_line": _csrc(code),
            }
        )
    return rows


def build_descriptor_catalog(
    descriptors_yaml: Path,
    *,
    fits_parquet: Path | None = None,
    versions: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Build the verified 46-row descriptor catalog from config and optional ``fits.parquet``."""
    yaml_path = Path(descriptors_yaml).expanduser()
    cfg = load_yaml_config(yaml_path)
    parsed = _validate_descriptor_config(cfg)
    yline = _find_yaml_lines(yaml_path.read_text(encoding="utf-8"))
    ver = dict(_installed_versions() if versions is None else versions)

    band_rows = _build_band_specs(parsed["bands"], ver, yline)
    param_rows = _build_param_specs(ver, len(band_rows))
    comp_rows = _build_complexity_specs(ver, yline, len(band_rows) + len(param_rows))
    specs = [*band_rows, *param_rows, *comp_rows]

    fits_reps: dict[str, list[str]] | None = None
    if fits_parquet is not None:
        fits_p = Path(fits_parquet).expanduser()
        fits = (
            pd.read_parquet(fits_p, columns=["analysis_mode", "unit_name", "representation"])
            if fits_p.suffix.lower() == ".parquet"
            else read_table(fits_p, drop_all_empty=False)
        )
        desc_fits = fits.loc[fits["analysis_mode"] == "descriptor"]
        fits_reps = (
            desc_fits.groupby("unit_name", dropna=False)["representation"]
            .apply(lambda s: sorted(s.dropna().astype(str).unique().tolist()))
            .to_dict()
        )
        expected_codes = {s["code_name"] for s in specs}
        if set(fits_reps) != expected_codes:
            raise ValueError(
                "Descriptor units in fits table do not match canonical 46 descriptors: "
                f"{sorted(set(fits_reps) ^ expected_codes)}"
            )

    rows: list[dict[str, Any]] = []
    for spec in specs:
        code = str(spec["code_name"])
        level = (
            _level_from_representations(fits_reps[code])
            if fits_reps is not None
            else str(spec["default_level"])
        )
        rows.append(
            {
                **{k: spec[k] for k in CSV_COLUMNS if k != "level"},
                "level": level,
                "winning_plain_name": _WINNING_NAME_OVERRIDES.get(code, spec["plain_name"]),
                "tex_name": spec["tex_name"],
                "tex_definition": spec["tex_definition"],
                "tex_parameters": spec["tex_parameters"],
            }
        )
    return pd.DataFrame(rows)


def load_descriptor_label_maps(
    *,
    feature_names_csv: Path | None = None,
    descriptors_yaml: Path | None = None,
    for_winning_analysis: bool = True,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(descriptor_code -> label, subfamily_code -> label)`` maps."""
    if feature_names_csv is not None:
        fn = read_table(Path(feature_names_csv).expanduser(), drop_all_empty=False)
        return (
            dict(zip(fn["code"].astype(str), fn["plain_name"].astype(str), strict=True)),
            dict(
                zip(
                    fn["subfamily_code"].astype(str),
                    fn["subfamily_label"].astype(str),
                    strict=True,
                )
            ),
        )
    if descriptors_yaml is not None:
        df = build_descriptor_catalog(descriptors_yaml)
        name_col = "winning_plain_name" if for_winning_analysis else "plain_name"
        return (
            dict(zip(df["code_name"].astype(str), df[name_col].astype(str), strict=True)),
            dict(zip(df["subfamily_code"].astype(str), df["subfamily_label"].astype(str))),
        )
    default_yaml = Path(__file__).resolve().parents[2] / "configs" / "descriptors.yaml"
    df = build_descriptor_catalog(default_yaml)
    name_col = "winning_plain_name" if for_winning_analysis else "plain_name"
    return (
        dict(zip(df["code_name"].astype(str), df[name_col].astype(str), strict=True)),
        dict(zip(df["subfamily_code"].astype(str), df["subfamily_label"].astype(str))),
    )


def parse_winning_analysis(
    analysis_code: str,
    desc_map: Mapping[str, str],
    subfam_map: Mapping[str, str],
    *,
    best_type: str | None = None,
) -> dict[str, str]:
    """Decode a 7-part pipe-delimited ``analysis_key`` string into human-readable labels."""
    parts = str(analysis_code).split("|")
    if len(parts) != 7:
        raise ValueError(f"Unexpected winning analysis key format: {analysis_code!r}")
    cleaning_code, level_code, kind_code, item_code, selection_code, reduction_code, model_code = (
        parts
    )
    if cleaning_code not in _CLEANING_MAP:
        raise KeyError(f"Unknown cleaning code: {cleaning_code!r}")
    if level_code not in _LEVEL_MAP:
        raise KeyError(f"Unknown level code: {level_code!r}")
    if kind_code not in _KIND_BASE_MAP:
        raise KeyError(f"Unknown kind code: {kind_code!r}")
    if model_code not in _MODEL_MAP:
        raise KeyError(f"Unknown model code: {model_code!r}")
    if selection_code not in {"baseline", "sfs"}:
        raise ValueError(f"Unexpected selection code: {selection_code!r}")

    if kind_code == "flat":
        if item_code != "all":
            raise ValueError(f"Unexpected flat item: {item_code!r}")
        if reduction_code == "all_dimensions":
            descriptors = "All descriptors"
        elif reduction_code == "pca_0.95":
            descriptors = "All descriptors (PCA 95%)"
        elif reduction_code.startswith("pca_"):
            descriptors = f"All descriptors (PCA {reduction_code.removeprefix('pca_')})"
        else:
            raise ValueError(f"Unexpected reduction code: {reduction_code!r}")
    elif kind_code == "subfamily":
        if item_code not in subfam_map:
            raise KeyError(f"Unknown subfamily code: {item_code!r}")
        descriptors = str(subfam_map[item_code])
    elif kind_code == "descriptor":
        if item_code not in desc_map:
            raise KeyError(f"Unknown descriptor code: {item_code!r}")
        descriptors = str(desc_map[item_code])
    else:
        descriptors = f"Electrode {item_code}"

    kind_base = _KIND_BASE_MAP[kind_code]
    if selection_code == "sfs":
        kind_display = f"{kind_base} (forward selection)"
        kind_bracket = f"{kind_base}, forward selection"
        selection_plain = "forward selection (10 features)"
        selection_note = (
            f"Forward selection (10 features) is a feature-selection step inside one of the "
            f"four analysis kinds (here, {kind_base}), not a fifth kind."
        )
        expected_type = "automatic_selection"
    else:
        kind_display = kind_base
        kind_bracket = kind_base
        selection_plain = "none"
        selection_note = ""
        expected_type = _EXPECTED_TYPES[kind_base]

    if kind_code == "flat" and reduction_code == "pca_0.95":
        desc_with_kind = f"All descriptors ({kind_bracket}, PCA 95%)"
    elif kind_code == "flat" and reduction_code.startswith("pca_"):
        desc_with_kind = (
            f"All descriptors ({kind_bracket}, PCA {reduction_code.removeprefix('pca_')})"
        )
    else:
        desc_with_kind = f"{descriptors} ({kind_bracket})"

    if best_type is not None and pd.notna(best_type) and str(best_type) != expected_type:
        raise ValueError(
            f"Mismatch between parsed kind {kind_display!r} ({expected_type}) "
            f"and best_type {best_type!r} for {analysis_code!r}"
        )

    level_plain = _LEVEL_MAP[level_code]
    cleaning_plain = _CLEANING_MAP[cleaning_code]
    level_cleaning_plain = f"{_LEVEL_PREFIX[level_code]}; {_CLEANING_SHORT_MAP[cleaning_code]}"
    model_plain = _MODEL_MAP[model_code]
    plain_summary = f"{descriptors}; {level_plain}; {cleaning_plain}; {kind_display}; {model_plain}"
    return {
        "winning_descriptors": descriptors,
        "winning_descriptors_kind": desc_with_kind,
        "winning_level": level_plain,
        "winning_cleaning": cleaning_plain,
        "winning_level_cleaning": level_cleaning_plain,
        "winning_kind_base": kind_base,
        "winning_selection": selection_plain,
        "winning_kind": kind_display,
        "winning_model": model_plain,
        "winning_analysis_plain": plain_summary,
        "selection_note": selection_note,
    }


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point to build and write the verified descriptor catalog table."""
    p = argparse.ArgumentParser(description="Build verified EEG descriptor catalog table.")
    p.add_argument("--descriptors-yaml", type=Path, required=True)
    p.add_argument("--fits-parquet", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    df = build_descriptor_catalog(args.descriptors_yaml, fits_parquet=args.fits_parquet)
    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        df[list(CSV_COLUMNS)].to_parquet(out, index=False)
    else:
        df[list(CSV_COLUMNS)].to_csv(out, index=False)
    return out


def cli() -> None:
    """Console entry point registered as ``eeg-descriptor-catalog``."""
    main()


if __name__ == "__main__":
    cli()
