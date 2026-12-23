"""Extract child-level fit and per-cell prediction tables from completed decoding sweeps."""

from __future__ import annotations

import argparse
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.decoding import proba_columns, read_sweep

from eeg_adhd_epilepsy.analysis.utils.ensemble import (
    active_proba_columns,
    child_unit_predictions,
)
from eeg_adhd_epilepsy.io.bids import bids_subject, read_participants
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = [
    "FIT_COLUMNS",
    "PREDICTION_BASE_COLUMNS",
    "PREDICTIONS_DIRNAME",
    "SELECTION_KEYS",
    "extract_decoding_runs",
    "main",
    "prediction_cell_filename",
    "prediction_cell_path",
    "qualify_fit_name",
    "select_decoding_analyses",
]

PREDICTIONS_DIRNAME = "predictions"

FIT_INT_COLUMNS: tuple[str, ...] = ("n_samples", "n_groups")
FIT_FLOAT_COLUMNS: tuple[str, ...] = (
    "roc_auc_mean",
    "roc_auc_std",
    "balanced_accuracy_mean",
    "balanced_accuracy_std",
    "accuracy_mean",
    "p_value",
)
FIT_COLUMNS: tuple[str, ...] = (
    "fit",
    "variant",
    "matched",
    "cohort",
    "kind",
    "representation",
    "run",
    "scope",
    "target",
    "analysis_mode",
    "unit_name",
    "family",
    "subfamily",
    "selection_mode",
    "reduction_mode",
    "primary",
    "model",
    "status",
    "reason",
    *FIT_INT_COLUMNS,
    *FIT_FLOAT_COLUMNS,
)
PREDICTION_STRING_COLUMNS: tuple[str, ...] = (
    "fit",
    "Model",
    "Group",
    "Group_id",
    "inference_unit",
)
PREDICTION_BASE_COLUMNS: tuple[str, ...] = (*PREDICTION_STRING_COLUMNS, "y_true")

_EXACT_SELECTION_MAP: dict[str, str] = {
    "variants": "variant",
    "cohorts": "cohort",
    "targets": "target",
    "scopes": "scope",
    "kinds": "kind",
    "representations": "representation",
    "analysis_modes": "analysis_mode",
    "selection_modes": "selection_mode",
    "reduction_modes": "reduction_mode",
    "models": "model",
}
_COHORT_PATTERN_KEYS = frozenset(
    {"cohort_prefixes", "cohort_suffixes", "cohort_substrings", "exclude_substrings"}
)
SELECTION_KEYS: frozenset[str] = (
    frozenset(_EXACT_SELECTION_MAP) | _COHORT_PATTERN_KEYS | frozenset({"matched", "min_children"})
)
_DIR_SELECTION_KEYS: frozenset[str] = (
    frozenset({"variants", "cohorts", "kinds", "matched"}) | _COHORT_PATTERN_KEYS
)


def qualify_fit_name(*, variant: str, matched: bool, cohort: str, run: str, fit: str) -> str:
    """Return the globally unique fit key shared by ``fits.parquet`` and prediction files."""
    return f"{variant}__{'matched' if matched else 'unmatched'}__{cohort}__{run}__{fit}"


def prediction_cell_filename(
    *, cohort: str, target: str, matched: bool, scope: str, kind: str
) -> str:
    """Return the parquet filename for one ``(cohort, target, matched, scope, kind)`` cell."""
    return f"{cohort}__{target}__{'matched' if matched else 'unmatched'}__{scope}__{kind}.parquet"


def prediction_cell_path(
    predictions_dir: Path,
    *,
    cohort: str,
    target: str,
    matched: bool,
    scope: str,
    kind: str,
) -> Path:
    """Return the path of one cell parquet inside ``predictions_dir``."""
    return Path(predictions_dir) / prediction_cell_filename(
        cohort=cohort, target=target, matched=matched, scope=scope, kind=kind
    )


def _validate_selection(selection: Mapping[str, Any] | None) -> dict[str, Any]:
    if not selection:
        return {}
    unknown = set(selection) - SELECTION_KEYS
    if unknown:
        raise ValueError(
            f"Unknown selection key(s) {sorted(unknown)}; allowed: {sorted(SELECTION_KEYS)}."
        )
    return dict(selection)


def select_decoding_analyses(
    df: pd.DataFrame,
    selection: Mapping[str, Any] | None,
) -> pd.DataFrame:
    """Filter a decoding fits or summaries DataFrame using one YAML selection dict."""
    spec = _validate_selection(selection)
    if not spec or df.empty:
        return df

    mask = pd.Series(True, index=df.index, dtype=bool)
    for key, col in _EXACT_SELECTION_MAP.items():
        vals = spec.get(key)
        if vals is None or (isinstance(vals, Sequence) and not isinstance(vals, str) and not vals):
            continue
        if col not in df.columns:
            raise KeyError(f"Selection key {key!r} requires column {col!r}.")
        allowed = {str(vals)} if isinstance(vals, str) else {str(v) for v in vals}
        mask &= df[col].astype(str).isin(allowed)

    if any(spec.get(k) for k in _COHORT_PATTERN_KEYS):
        if "cohort" not in df.columns:
            raise KeyError("Cohort pattern selection requires column 'cohort'.")
        cohorts = df["cohort"].astype(str)
        if prefixes := spec.get("cohort_prefixes"):
            mask &= cohorts.str.startswith(tuple(map(str, prefixes)))
        if suffixes := spec.get("cohort_suffixes"):
            mask &= cohorts.str.endswith(tuple(map(str, suffixes)))
        if substrings := spec.get("cohort_substrings"):
            sub_m = pd.Series(False, index=df.index, dtype=bool)
            for token in substrings:
                sub_m |= cohorts.str.contains(str(token), regex=False)
            mask &= sub_m
        if excludes := spec.get("exclude_substrings"):
            for token in excludes:
                mask &= ~cohorts.str.contains(str(token), regex=False)

    matched_val = spec.get("matched")
    if matched_val is not None:
        if "matched" not in df.columns:
            raise KeyError("Selection key 'matched' requires column 'matched'.")
        allowed_m = (
            {bool(matched_val)} if isinstance(matched_val, bool) else {bool(v) for v in matched_val}
        )
        if allowed_m:
            mask &= df["matched"].astype(bool).isin(allowed_m)

    min_ch = spec.get("min_children")
    if min_ch is not None:
        if "n_children" not in df.columns:
            raise KeyError("Selection key 'min_children' requires column 'n_children'.")
        mask &= pd.to_numeric(df["n_children"], errors="coerce") >= int(min_ch)

    return df.loc[mask]


def _clean_id(value: Any) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return str(int(value)) if float(value).is_integer() else str(value)
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") and text[:-2].isdigit() else text


def _participant_child_maps(participants_tsv: Path) -> tuple[dict[str, str], set[str]]:
    participants = read_participants(participants_tsv)
    if "patient_group_id" not in participants.columns:
        raise ValueError(f"Participants table {participants_tsv} is missing 'patient_group_id'.")
    sub_to_child: dict[str, str] = {}
    valid_children: set[str] = set()
    for subj, raw_gid in zip(
        participants["subject"], participants["patient_group_id"], strict=True
    ):
        if pd.isna(raw_gid) or str(raw_gid).strip() == "":
            continue
        cid = _clean_id(raw_gid)
        sub_to_child[f"sub-{subj}"] = cid
        valid_children.add(cid)
    if not valid_children:
        raise ValueError(f"Participants table {participants_tsv} has no valid 'patient_group_id'.")
    return sub_to_child, valid_children


def _resolve_child_ids(
    preds: pd.DataFrame,
    *,
    matched: bool,
    sub_to_child: Mapping[str, str],
    valid_children: set[str],
    run_dir: Path,
) -> pd.Series:
    candidates = (
        ("Group_id", "group_id", "Subject")
        if matched
        else (
            "Group_id",
            "group_id",
            "Subject",
            "Group",
        )
    )
    col = next((c for c in candidates if c in preds.columns and preds[c].notna().any()), None)
    if col is None:
        raise ValueError(f"No child ID column found in {run_dir / 'predictions.parquet'}.")
    raw = preds[col]
    if raw.isna().any():
        raise ValueError(f"Missing child ID(s) in {col!r} of {run_dir / 'predictions.parquet'}.")
    mapping: dict[Any, str] = {}
    unknown: list[str] = []
    for val in pd.unique(raw):
        text = _clean_id(val)
        if not text:
            unknown.append(repr(val))
        elif col == "Subject" or text.startswith("sub-"):
            key = f"sub-{bids_subject(text)}"
            if key in sub_to_child:
                mapping[val] = sub_to_child[key]
            else:
                unknown.append(text)
        elif text in valid_children:
            mapping[val] = text
        else:
            unknown.append(text)
    if unknown:
        raise ValueError(
            f"Unknown child ID(s) not in participants.tsv patient_group_id "
            f"for {run_dir}: {sorted(set(unknown))[:10]}"
        )
    return raw.map(mapping).astype("string")


def _resolve_pair_values(preds: pd.DataFrame, *, run_dir: Path) -> pd.Series:
    pair_col = next(
        (c for c in ("match_pair", "Group") if c in preds.columns and preds[c].notna().any()),
        None,
    )
    if pair_col is None:
        raise ValueError(f"Matched run {run_dir} is missing a pair column ('match_pair'/'Group').")
    raw = preds[pair_col]
    if raw.isna().any() or raw.astype(str).str.strip().eq("").any():
        raise ValueError(f"Missing pair identifier(s) in {pair_col!r} of {run_dir}.")
    return raw.astype(str)


def _normalize_fit_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for col in FIT_COLUMNS:
        series = frame[col] if col in frame.columns else pd.Series(pd.NA, index=frame.index)
        if col == "matched":
            out[col] = series.astype(bool)
        elif col == "primary":
            out[col] = series.astype("boolean")
        elif col in FIT_INT_COLUMNS:
            out[col] = pd.to_numeric(series, errors="raise").astype("Int64")
        elif col in FIT_FLOAT_COLUMNS:
            out[col] = pd.to_numeric(series, errors="raise").astype(np.float64)
        else:
            out[col] = series.astype("string")
    return out.reset_index(drop=True)


def _normalize_prediction_frame(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = [*PREDICTION_BASE_COLUMNS, *proba_columns(frame.columns)]
    out = pd.DataFrame(index=frame.index)
    for col in ordered:
        series = frame[col] if col in frame.columns else pd.Series(np.nan, index=frame.index)
        if col in PREDICTION_STRING_COLUMNS:
            out[col] = series.astype("string")
        elif col == "y_true":
            out[col] = pd.to_numeric(series, errors="raise").astype(np.int64)
        else:
            out[col] = pd.to_numeric(series, errors="raise").astype(np.float64)
    return out.reset_index(drop=True)


def _resolve_variant_roots(
    variants: Mapping[str, str | Path],
    *,
    results_root: Path | None,
    selected_variants: Sequence[str] | None,
) -> dict[str, Path]:
    wanted = {str(v) for v in selected_variants} if selected_variants else None
    if wanted is not None:
        unknown = wanted - {str(k) for k in variants}
        if unknown:
            raise ValueError(f"Unknown variant(s) {sorted(unknown)}.")
    resolved: dict[str, Path] = {}
    for name, folder in variants.items():
        vname = str(name)
        if wanted is not None and vname not in wanted:
            continue
        raw = Path(folder).expanduser()
        path = raw if raw.is_absolute() or results_root is None else Path(results_root) / raw
        if not path.is_dir():
            raise FileNotFoundError(f"Variant directory not found for {vname!r}: {path}")
        resolved[vname] = path.resolve()
    if not resolved:
        raise ValueError("No variants selected for decoding extraction.")
    return resolved


def _discover_run_dirs(
    variant_roots: Mapping[str, Path],
    *,
    kinds: Sequence[str],
    dir_selection: Mapping[str, Any],
) -> dict[tuple[str, bool], list[tuple[str, str, Path]]]:
    """Return ``(cohort, matched) -> [(variant, kind, run_dir), ...]`` filtered by selection."""
    rows: list[dict[str, Any]] = []
    for variant, root in variant_roots.items():
        for cohort_dir in sorted(root.iterdir()):
            if not cohort_dir.is_dir():
                continue
            is_matched = cohort_dir.name.endswith("_matched")
            cohort = cohort_dir.name.removesuffix("_matched") if is_matched else cohort_dir.name
            for kind in kinds:
                for run_dir in sorted(cohort_dir.glob(f"{kind}_cfg-*")):
                    if run_dir.is_dir():
                        rows.append(
                            {
                                "variant": variant,
                                "cohort": cohort,
                                "matched": is_matched,
                                "kind": kind,
                                "run_dir": run_dir,
                            }
                        )
    if not rows:
        return {}
    selected = select_decoding_analyses(pd.DataFrame(rows), dir_selection)
    by_cohort: dict[tuple[str, bool], list[tuple[str, str, Path]]] = {}
    for rec in selected.itertuples(index=False):
        by_cohort.setdefault((str(rec.cohort), bool(rec.matched)), []).append(
            (str(rec.variant), str(rec.kind), Path(rec.run_dir))
        )
    return dict(sorted(by_cohort.items()))


def _extract_run_predictions(
    *,
    raw_preds: pd.DataFrame,
    succ_fits: pd.DataFrame,
    raw_to_qualified: Mapping[str, str],
    matched: bool,
    within_child_set: set[str],
    sub_to_child: Mapping[str, str],
    valid_children: set[str],
    run_dir: Path,
) -> list[tuple[str, str, pd.DataFrame]]:
    """Aggregate one run's predictions per child/unit; returns ``(target, scope, frame)`` list."""
    missing = {"fit", "Model", "y_true"} - set(raw_preds.columns)
    if missing:
        raise ValueError(f"{run_dir / 'predictions.parquet'} is missing {sorted(missing)}.")
    if raw_preds["y_true"].isna().any():
        raise ValueError(f"Missing 'y_true' label(s) in {run_dir / 'predictions.parquet'}.")
    y_num = pd.to_numeric(raw_preds["y_true"], errors="raise")
    if not np.all(np.isfinite(y_num)) or not np.all(np.equal(np.mod(y_num, 1), 0)):
        raise ValueError(f"Non-integer 'y_true' label(s) in {run_dir / 'predictions.parquet'}.")

    child_ids = _resolve_child_ids(
        raw_preds,
        matched=matched,
        sub_to_child=sub_to_child,
        valid_children=valid_children,
        run_dir=run_dir,
    )
    pair_vals = _resolve_pair_values(raw_preds, run_dir=run_dir) if matched else None
    preds_by_fm = {
        (str(f), str(m)): part
        for (f, m), part in raw_preds.groupby(
            [raw_preds["fit"].astype(str), raw_preds["Model"].astype(str)], sort=False
        )
    }
    out: list[tuple[str, str, pd.DataFrame]] = []
    for raw_fit, model_name, target, scope in zip(
        succ_fits["fit"].astype(str),
        succ_fits["model"].astype(str),
        succ_fits["target"].astype(str),
        succ_fits["scope"].astype(str),
        strict=True,
    ):
        part = preds_by_fm.get((raw_fit, model_name))
        if part is None or part.empty:
            raise ValueError(f"Missing predictions for ({raw_fit!r}, {model_name!r}) in {run_dir}.")
        work = part.copy()
        work["Group_id"] = child_ids.loc[work.index].to_numpy()
        work["y_true"] = y_num.loc[work.index].to_numpy(dtype=np.int64)
        work["inference_unit"] = (
            work["Group_id"].astype(str) + "_" + work["y_true"].astype(str)
            if target in within_child_set
            else work["Group_id"].astype(str)
        )
        unit_to_pair: pd.Series | None = None
        if pair_vals is not None:
            part_pairs = pair_vals.loc[work.index]
            counts = part_pairs.groupby(work["inference_unit"], sort=False).nunique(dropna=False)
            if (counts > 1).any():
                bad = sorted(counts.index[counts > 1].astype(str))[:5]
                raise ValueError(f"Conflicting matched pairs for unit(s) {bad} in {run_dir}.")
            unit_to_pair = part_pairs.groupby(work["inference_unit"], sort=False).first()

        pcols = active_proba_columns(work)
        if not pcols:
            raise ValueError(
                f"No non-null probability columns for ({raw_fit!r}, {model_name!r}) in {run_dir}."
            )
        # Reuses coco-pipe's aggregate_predictions_for_inference via child_unit_predictions:
        # averages windows in float64 per inference_unit and raises ValueError if y_true varies.
        units = child_unit_predictions(work)
        group_s = (
            units["unit_key"].map(unit_to_pair).astype(str)
            if unit_to_pair is not None
            else units["child"].astype(str)
        )
        frame = pd.DataFrame(
            {
                "fit": np.full(len(units), raw_to_qualified[raw_fit], dtype=object),
                "Model": np.full(len(units), model_name, dtype=object),
                "Group": group_s.to_numpy(dtype=object),
                "Group_id": units["child"].astype(str).to_numpy(dtype=object),
                "inference_unit": units["unit_key"].astype(str).to_numpy(dtype=object),
                "y_true": units["y"].to_numpy(dtype=np.int64),
                **{c: units[c].to_numpy(dtype=np.float64) for c in pcols},
            }
        )
        out.append((target, scope, frame))
    return out


def _flush_cohort_predictions(
    cell_frames: Mapping[tuple[str, str, str], list[pd.DataFrame]],
    *,
    predictions_dir: Path,
    cohort: str,
    matched: bool,
    within_child_set: set[str],
) -> None:
    """Validate and atomically write one parquet per ``(target, scope, kind)`` cell of a cohort."""
    for (target, scope, kind), frames in sorted(cell_frames.items()):
        cell_df = _normalize_prediction_frame(pd.concat(frames, ignore_index=True))
        if cell_df.duplicated(subset=["fit", "Model", "inference_unit"]).any():
            raise ValueError(
                f"Duplicate (fit, Model, inference_unit) in {(cohort, target, matched, scope)}."
            )
        if target not in within_child_set:
            n_labels = cell_df.groupby("Group_id", sort=False)["y_true"].nunique()
            if (n_labels > 1).any():
                bad = sorted(n_labels.index[n_labels > 1].astype(str))[:5]
                raise ValueError(
                    f"Conflicting labels across fits for child(ren) {bad} in "
                    f"cohort={cohort!r}, target={target!r}."
                )
        write_table(
            cell_df,
            prediction_cell_path(
                predictions_dir,
                cohort=cohort,
                target=target,
                matched=matched,
                scope=scope,
                kind=kind,
            ),
        )


def extract_decoding_runs(
    *,
    variants: Mapping[str, str | Path],
    participants_tsv: Path,
    output_dir: Path,
    results_root: Path | None = None,
    selection: Mapping[str, Any] | None = None,
    kinds: Sequence[str] = ("descriptors", "metadata"),
    within_child_targets: Collection[str] = ("condition_separation",),
) -> tuple[Path, Path]:
    """Extract ``fits.parquet`` and per-cell ``predictions/*.parquet`` from completed sweeps."""
    spec = _validate_selection(selection)
    sub_to_child, valid_children = _participant_child_maps(Path(participants_tsv).expanduser())
    variant_roots = _resolve_variant_roots(
        variants, results_root=results_root, selected_variants=spec.get("variants")
    )
    kind_list = list(dict.fromkeys(str(k) for k in (spec.get("kinds") or kinds)))
    dir_spec = {k: v for k, v in spec.items() if k in _DIR_SELECTION_KEYS}
    row_spec = {k: v for k, v in spec.items() if k != "min_children"}
    within_child_set = {str(t) for t in within_child_targets}

    out = Path(output_dir).expanduser().resolve()
    predictions_dir = out / PREDICTIONS_DIRNAME
    predictions_dir.mkdir(parents=True, exist_ok=True)

    runs_by_cohort = _discover_run_dirs(variant_roots, kinds=kind_list, dir_selection=dir_spec)
    fit_frames: list[pd.DataFrame] = []
    seen_fit_models: set[tuple[str, str]] = set()

    for (cohort_name, is_matched), run_entries in runs_by_cohort.items():
        cell_frames: dict[tuple[str, str, str], list[pd.DataFrame]] = {}
        for variant_name, kind, run_dir in run_entries:
            if not (run_dir / "_SUCCESS").is_file():
                raise RuntimeError(f"Run is missing _SUCCESS marker: {run_dir}")
            pred_path = run_dir / "predictions.parquet"
            if not pred_path.is_file():
                raise FileNotFoundError(f"Missing predictions file: {pred_path}")

            sweep = read_sweep(run_dir)
            if sweep.status != "SUCCESS":
                raise RuntimeError(
                    f"Run {run_dir} has status {sweep.status!r}, expected 'SUCCESS'."
                )
            if sweep.results.empty:
                continue

            cfg_path = run_dir / "config_used.yaml"
            if not cfg_path.is_file():
                raise FileNotFoundError(f"Missing run config file: {cfg_path}")
            rep = str(load_yaml_config(cfg_path).get("representation", "recording"))

            annotated = sweep.results.copy()
            annotated["kind"] = kind
            annotated["representation"] = rep
            annotated["run"] = run_dir.name
            annotated["variant"] = variant_name
            annotated["matched"] = is_matched
            annotated["cohort"] = cohort_name
            annotated = select_decoding_analyses(annotated, row_spec)
            if annotated.empty:
                continue

            succ = annotated.loc[annotated["status"].astype(str) == "success"]
            if not succ.empty:
                if (
                    "fit" not in succ.columns
                    or succ["fit"].isna().any()
                    or succ["fit"].astype(str).str.strip().eq("").any()
                ):
                    raise ValueError(f"Successful fit row missing 'fit' in {run_dir}.")
                if (
                    "model" not in succ.columns
                    or succ["model"].isna().any()
                    or succ["model"].astype(str).str.strip().eq("").any()
                ):
                    raise ValueError(f"Successful fit row missing 'model' in {run_dir}.")

            raw_to_qualified: dict[str, str] = {}
            qualified_col: list[Any] = []
            raw_fits = annotated["fit"] if "fit" in annotated.columns else [pd.NA] * len(annotated)
            for raw_fit in raw_fits:
                if pd.isna(raw_fit) or str(raw_fit).strip() == "":
                    qualified_col.append(pd.NA)
                else:
                    rf = str(raw_fit)
                    qf = qualify_fit_name(
                        variant=variant_name,
                        matched=is_matched,
                        cohort=cohort_name,
                        run=run_dir.name,
                        fit=rf,
                    )
                    raw_to_qualified[rf] = qf
                    qualified_col.append(qf)
            annotated["fit"] = qualified_col

            models = (
                annotated["model"] if "model" in annotated.columns else [pd.NA] * len(annotated)
            )
            for qf, mod in zip(annotated["fit"], models, strict=True):
                if pd.isna(qf) or pd.isna(mod):
                    continue
                key = (str(qf), str(mod))
                if key in seen_fit_models:
                    raise ValueError(f"Duplicate (fit, Model) pair: {key}")
                seen_fit_models.add(key)

            fit_frames.append(_normalize_fit_frame(annotated))
            if not succ.empty:
                raw_preds = sweep.predictions(succ)
                if raw_preds.empty:
                    raise ValueError(
                        f"Empty predictions for {len(succ)} successful fit(s) in {run_dir}."
                    )
                for target, scope, frame in _extract_run_predictions(
                    raw_preds=raw_preds,
                    succ_fits=succ,
                    raw_to_qualified=raw_to_qualified,
                    matched=is_matched,
                    within_child_set=within_child_set,
                    sub_to_child=sub_to_child,
                    valid_children=valid_children,
                    run_dir=run_dir,
                ):
                    cell_frames.setdefault((target, scope, kind), []).append(frame)

        _flush_cohort_predictions(
            cell_frames,
            predictions_dir=predictions_dir,
            cohort=cohort_name,
            matched=is_matched,
            within_child_set=within_child_set,
        )

    if not fit_frames:
        raise ValueError("No decoding fits matched the requested selection.")
    fits_path = write_table(
        _normalize_fit_frame(pd.concat(fit_frames, ignore_index=True)), out / "fits.parquet"
    )
    return fits_path, predictions_dir


def _parse_variant_overrides(items: Sequence[str]) -> dict[str, Path]:
    overrides: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected VARIANT=PATH for --variant-dir, got {item!r}.")
        name, path_str = (part.strip() for part in item.split("=", 1))
        if not name or not path_str:
            raise ValueError(f"Invalid --variant-dir specification: {item!r}.")
        overrides[name] = Path(path_str)
    return overrides


def main(argv: Sequence[str] | None = None) -> tuple[Path, Path]:
    """CLI entry point for extracting ``fits.parquet`` and per-cell ``predictions/*.parquet``."""
    p = argparse.ArgumentParser(
        description="Extract fit inventory and per-cell child predictions from completed sweeps."
    )
    p.add_argument("--config", type=Path, required=True, help="Extraction YAML config.")
    p.add_argument("--participants-tsv", type=Path, required=True, help="BIDS participants.tsv.")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory.")
    p.add_argument(
        "--results-root", type=Path, default=None, help="Base dir for relative variants."
    )
    p.add_argument("--selection-config", type=Path, default=None, help="Optional selection YAML.")
    p.add_argument("--variant-dir", action="append", default=[], metavar="VARIANT=PATH")
    p.add_argument("--variant", action="extend", nargs="+", default=None)
    p.add_argument("--cohort", action="extend", nargs="+", default=None)
    p.add_argument("--cohort-prefix", action="extend", nargs="+", default=None)
    p.add_argument("--target", action="extend", nargs="+", default=None)
    p.add_argument("--scope", action="extend", nargs="+", default=None)
    p.add_argument("--kind", action="extend", nargs="+", default=None)
    mg = p.add_mutually_exclusive_group()
    mg.add_argument("--matched-only", action="store_true")
    mg.add_argument("--unmatched-only", action="store_true")
    args = p.parse_args(argv)

    cfg = load_yaml_config(Path(args.config).expanduser().resolve())
    variants = dict(cfg["variants"]) | _parse_variant_overrides(args.variant_dir)
    selection: dict[str, Any] = dict(cfg.get("selection") or {})
    if args.selection_config is not None:
        selection.update(load_yaml_config(Path(args.selection_config).expanduser().resolve()))
    for cli_attr, sel_key in (
        ("variant", "variants"),
        ("cohort", "cohorts"),
        ("cohort_prefix", "cohort_prefixes"),
        ("target", "targets"),
        ("scope", "scopes"),
        ("kind", "kinds"),
    ):
        val = getattr(args, cli_attr)
        if val is not None:
            selection[sel_key] = val
    if args.matched_only:
        selection["matched"] = True
    elif args.unmatched_only:
        selection["matched"] = False

    return extract_decoding_runs(
        variants=variants,
        participants_tsv=args.participants_tsv,
        output_dir=args.output_dir,
        results_root=args.results_root,
        selection=selection,
        kinds=cfg.get("kinds", ("descriptors", "metadata")),
        within_child_targets=cfg.get("within_child_targets", ("condition_separation",)),
    )


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-extract``."""
    main()


if __name__ == "__main__":
    cli()
