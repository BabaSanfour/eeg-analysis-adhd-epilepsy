"""Extract child-level fit and per-cell prediction tables from completed decoding sweeps."""

from __future__ import annotations

import argparse
import json
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.decoding import proba_columns, read_sweep

from eeg_adhd_epilepsy.analysis.utils.ensemble import active_proba_columns, child_unit_predictions
from eeg_adhd_epilepsy.io.bids import bids_subject, read_participants
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

__all__ = [
    "DEFAULT_KINDS",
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
DEFAULT_KINDS: tuple[str, ...] = ("descriptors", "metadata")
FIT_INT_COLUMNS: tuple[str, ...] = ("n_samples", "n_groups")
FIT_FLOAT_COLUMNS: tuple[str, ...] = tuple(
    "roc_auc_mean roc_auc_std balanced_accuracy_mean balanced_accuracy_std"
    " accuracy_mean p_value".split()
)
FIT_COLUMNS: tuple[str, ...] = (
    *"fit variant matched cohort kind representation run scope target analysis_mode unit_name"
    " family subfamily selection_mode reduction_mode primary model status reason".split(),
    *FIT_INT_COLUMNS,
    *FIT_FLOAT_COLUMNS,
)
PREDICTION_STRING_COLUMNS: tuple[str, ...] = ("fit", "Model", "Group", "Group_id", "inference_unit")
PREDICTION_BASE_COLUMNS: tuple[str, ...] = (*PREDICTION_STRING_COLUMNS, "y_true")

_EXACT_SELECTION_MAP: dict[str, str] = {
    f"{col}s": col
    for col in (
        "variant",
        "cohort",
        "target",
        "scope",
        "kind",
        "representation",
        "analysis_mode",
        "selection_mode",
        "reduction_mode",
        "model",
    )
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
    predictions_dir: Path, *, cohort: str, target: str, matched: bool, scope: str, kind: str
) -> Path:
    """Return the path of one cell parquet inside ``predictions_dir``."""
    return Path(predictions_dir) / prediction_cell_filename(
        cohort=cohort, target=target, matched=matched, scope=scope, kind=kind
    )


def _validate_selection(selection: Mapping[str, Any] | None) -> dict[str, Any]:
    if not selection:
        return {}
    if unknown := set(selection) - SELECTION_KEYS:
        raise ValueError(
            f"Unknown selection key(s) {sorted(unknown)}; allowed: {sorted(SELECTION_KEYS)}."
        )
    spec: dict[str, Any] = {}
    for key, val in selection.items():
        if val is None:
            continue
        if key == "min_children":
            if isinstance(val, bool):
                raise ValueError("Selection key 'min_children' must be an integer, not bool.")
            spec[key] = int(val)
            continue
        if key == "matched" and isinstance(val, bool):
            items: list[Any] = [val]
        elif isinstance(val, str):
            items = [val] if val else []
        elif isinstance(val, Collection):
            items = list(val)
        else:
            raise ValueError(f"Invalid value for selection key {key!r}: {val!r}.")
        if not items:
            raise ValueError(
                f"Selection key {key!r} must not be empty; omit it or set null to leave unfiltered."
            )
        spec[key] = [bool(v) for v in items] if key == "matched" else [str(v) for v in items]
    return spec


def select_decoding_analyses(df: pd.DataFrame, selection: Mapping[str, Any] | None) -> pd.DataFrame:
    """Filter a decoding fits or summaries DataFrame using one YAML selection dict."""
    spec = _validate_selection(selection)
    if not spec or df.empty:
        return df

    mask = pd.Series(True, index=df.index, dtype=bool)
    for key, col in _EXACT_SELECTION_MAP.items():
        if (vals := spec.get(key)) is not None:
            if col not in df.columns:
                raise KeyError(f"Selection key {key!r} requires column {col!r}.")
            mask &= df[col].astype(str).isin(set(vals))

    if any(k in spec for k in _COHORT_PATTERN_KEYS):
        if "cohort" not in df.columns:
            raise KeyError("Cohort pattern selection requires column 'cohort'.")
        cohorts = df["cohort"].astype(str)
        if prefixes := spec.get("cohort_prefixes"):
            mask &= cohorts.str.startswith(tuple(prefixes))
        if suffixes := spec.get("cohort_suffixes"):
            mask &= cohorts.str.endswith(tuple(suffixes))
        if substrings := spec.get("cohort_substrings"):
            mask &= pd.concat(
                [cohorts.str.contains(tok, regex=False) for tok in substrings], axis=1
            ).any(axis=1)
        for tok in spec.get("exclude_substrings", ()):
            mask &= ~cohorts.str.contains(tok, regex=False)

    if (matched_vals := spec.get("matched")) is not None:
        if "matched" not in df.columns:
            raise KeyError("Selection key 'matched' requires column 'matched'.")
        mask &= df["matched"].astype(bool).isin(set(matched_vals))

    if (min_ch := spec.get("min_children")) is not None:
        if "n_children" not in df.columns:
            raise KeyError("Selection key 'min_children' requires column 'n_children'.")
        mask &= pd.to_numeric(df["n_children"], errors="coerce") >= min_ch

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
    cands = (
        ("Group_id", "group_id", "Subject")
        if matched
        else (
            "Group_id",
            "group_id",
            "Subject",
            "Group",
        )
    )
    col = next((c for c in cands if c in preds.columns and preds[c].notna().any()), None)
    if col is None:
        raise ValueError(f"No child ID column found in {run_dir / 'predictions.parquet'}.")
    raw = preds[col]
    if raw.isna().any():
        raise ValueError(f"Missing child ID(s) in {col!r} of {run_dir / 'predictions.parquet'}.")
    mapping: dict[Any, str] = {}
    unknown: list[str] = []
    for val in pd.unique(raw):
        text = _clean_id(val)
        cid = (
            sub_to_child.get(f"sub-{bids_subject(text)}")
            if text and (col == "Subject" or text.startswith("sub-"))
            else (text if text in valid_children else None)
        )
        if cid is not None:
            mapping[val] = cid
        else:
            unknown.append(text or repr(val))
    if unknown:
        raise ValueError(
            f"Unknown child ID(s) not in participants.tsv patient_group_id "
            f"for {run_dir}: {sorted(set(unknown))[:10]}"
        )
    return raw.map(mapping).astype("string")


def _resolve_pair_values(preds: pd.DataFrame, *, run_dir: Path) -> pd.Series:
    pair_col = next(
        (c for c in ("match_pair", "Group") if c in preds.columns and preds[c].notna().any()), None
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
    out = pd.DataFrame(index=frame.index)
    for col in (*PREDICTION_BASE_COLUMNS, *proba_columns(frame.columns)):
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
    wanted = set(selected_variants) if selected_variants is not None else None
    if wanted is not None and (unknown := wanted - {str(k) for k in variants}):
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
    variant_roots: Mapping[str, Path], *, kinds: Sequence[str], dir_selection: Mapping[str, Any]
) -> dict[tuple[str, bool], list[tuple[str, str, Path]]]:
    rows = [
        {
            "variant": variant,
            "cohort": cdir.name.removesuffix("_matched"),
            "matched": cdir.name.endswith("_matched"),
            "kind": kind,
            "run_dir": rdir,
        }
        for variant, root in variant_roots.items()
        for cdir in sorted(root.iterdir())
        if cdir.is_dir()
        for kind in kinds
        for rdir in sorted(cdir.glob(f"{kind}_cfg-*"))
        if rdir.is_dir()
    ]
    if not rows:
        return {}
    selected = select_decoding_analyses(pd.DataFrame(rows), dir_selection)
    by_cohort: dict[tuple[str, bool], list[tuple[str, str, Path]]] = {}
    for rec in selected.itertuples(index=False):
        by_cohort.setdefault((str(rec.cohort), bool(rec.matched)), []).append(
            (str(rec.variant), str(rec.kind), Path(rec.run_dir))
        )
    return dict(sorted(by_cohort.items()))


def _load_verified_sweep(run_dir: Path) -> Any:
    """Read a sweep and verify it is ``_SUCCESS`` or an accounted finalized ``_PARTIAL`` run."""
    has_success = (run_dir / "_SUCCESS").is_file()
    if not has_success and not (run_dir / "_PARTIAL").is_file():
        raise RuntimeError(f"Run is missing _SUCCESS or _PARTIAL marker: {run_dir}")

    summary: dict[str, Any] | None = None
    if not has_success:
        summary_path = run_dir / "runs" / "run_summary.json"
        if not summary_path.is_file():
            raise RuntimeError(f"Partial run is missing runs/run_summary.json: {run_dir}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(summary, dict) or summary.get("status") != "PARTIAL":
            raise RuntimeError(f"Partial run {run_dir} has invalid run_summary.json status.")

    if not (run_dir / "predictions.parquet").is_file():
        raise FileNotFoundError(f"Missing predictions file: {run_dir / 'predictions.parquet'}")

    sweep = read_sweep(run_dir)
    if has_success:
        if sweep.status != "SUCCESS":
            raise RuntimeError(f"Run {run_dir} has status {sweep.status!r}, expected 'SUCCESS'.")
        return sweep

    assert summary is not None
    skipped = summary.get("skipped", [])
    if sweep.status != "PARTIAL" or not isinstance(skipped, list):
        raise RuntimeError(f"Partial run {run_dir} has invalid status or skipped list.")
    statuses = (
        sweep.results["status"].astype(str)
        if "status" in sweep.results.columns
        else pd.Series(dtype="string")
    )
    n_total, n_succ, n_fail = (
        len(sweep.results),
        int((statuses == "success").sum()),
        int((statuses == "failed").sum()),
    )
    if (
        summary.get("unit_total") != n_total
        or summary.get("unit_success") != n_succ
        or summary.get("unit_failed") != n_fail + len(skipped)
    ):
        raise RuntimeError(
            f"Partial run {run_dir} failed run_summary.json accounting: "
            f"summary=({summary.get('unit_total')}, {summary.get('unit_success')}, "
            f"{summary.get('unit_failed')}) vs results=({n_total}, {n_succ}, "
            f"failed={n_fail}, skipped={len(skipped)})."
        )
    return sweep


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
    if missing := {"fit", "Model", "y_true"} - set(raw_preds.columns):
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
        units = child_unit_predictions(work)
        group_s = (
            units["unit_key"].map(unit_to_pair).astype(str)
            if unit_to_pair is not None
            else units["child"].astype(str)
        )
        frame = pd.DataFrame(
            {
                "fit": raw_to_qualified[raw_fit],
                "Model": model_name,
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


def _qualify_and_check_unique(
    annotated: pd.DataFrame,
    *,
    variant: str,
    matched: bool,
    cohort: str,
    run_name: str,
    seen_fit_models: set[tuple[str, str]],
) -> dict[str, str]:
    raw_to_qualified: dict[str, str] = {}
    raw_fits = annotated["fit"] if "fit" in annotated.columns else [pd.NA] * len(annotated)
    models = annotated["model"] if "model" in annotated.columns else [pd.NA] * len(annotated)
    qualified: list[Any] = []
    for raw_fit, mod in zip(raw_fits, models, strict=True):
        if pd.isna(raw_fit) or str(raw_fit).strip() == "":
            qualified.append(pd.NA)
            continue
        rf = str(raw_fit)
        qf = qualify_fit_name(variant=variant, matched=matched, cohort=cohort, run=run_name, fit=rf)
        raw_to_qualified[rf] = qf
        qualified.append(qf)
        if not pd.isna(mod):
            key = (qf, str(mod))
            if key in seen_fit_models:
                raise ValueError(f"Duplicate (fit, Model) pair: {key}")
            seen_fit_models.add(key)
    annotated["fit"] = qualified
    return raw_to_qualified


def extract_decoding_runs(
    *,
    variants: Mapping[str, str | Path],
    participants_tsv: Path,
    output_dir: Path,
    results_root: Path | None = None,
    selection: Mapping[str, Any] | None = None,
    within_child_targets: Collection[str] = ("condition_separation",),
) -> tuple[Path, Path]:
    """Extract ``fits.parquet`` and per-cell ``predictions/*.parquet`` from completed sweeps."""
    spec = _validate_selection(selection)
    out = Path(output_dir).expanduser().resolve()
    predictions_dir = out / PREDICTIONS_DIRNAME
    if predictions_dir.exists() and any(predictions_dir.iterdir()):
        raise FileExistsError(
            f"Predictions directory already exists and is non-empty: {predictions_dir}"
        )

    sub_to_child, valid_children = _participant_child_maps(Path(participants_tsv).expanduser())
    variant_roots = _resolve_variant_roots(
        variants, results_root=results_root, selected_variants=spec.get("variants")
    )
    kind_list = list(dict.fromkeys(spec.get("kinds") or DEFAULT_KINDS))
    dir_spec = {k: v for k, v in spec.items() if k in _DIR_SELECTION_KEYS}
    row_spec = {k: v for k, v in spec.items() if k != "min_children"}
    within_child_set = {str(t) for t in within_child_targets}

    predictions_dir.mkdir(parents=True, exist_ok=True)
    runs_by_cohort = _discover_run_dirs(variant_roots, kinds=kind_list, dir_selection=dir_spec)
    fit_frames: list[pd.DataFrame] = []
    seen_fit_models: set[tuple[str, str]] = set()

    for (cohort_name, is_matched), run_entries in runs_by_cohort.items():
        cell_frames: dict[tuple[str, str, str], list[pd.DataFrame]] = {}
        for variant_name, kind, run_dir in run_entries:
            sweep = _load_verified_sweep(run_dir)
            if sweep.results.empty:
                continue
            cfg_path = run_dir / "config_used.yaml"
            if not cfg_path.is_file():
                raise FileNotFoundError(f"Missing run config file: {cfg_path}")
            rep = str(load_yaml_config(cfg_path).get("representation", "recording"))

            annotated = select_decoding_analyses(
                sweep.results.assign(
                    kind=kind,
                    representation=rep,
                    run=run_dir.name,
                    variant=variant_name,
                    matched=is_matched,
                    cohort=cohort_name,
                ),
                row_spec,
            )
            if annotated.empty:
                continue

            succ = annotated.loc[annotated["status"].astype(str) == "success"]
            for req_col in ("fit", "model"):
                if not succ.empty and (
                    req_col not in succ.columns
                    or succ[req_col].isna().any()
                    or succ[req_col].astype(str).str.strip().eq("").any()
                ):
                    raise ValueError(f"Successful fit row missing {req_col!r} in {run_dir}.")

            raw_to_qualified = _qualify_and_check_unique(
                annotated,
                variant=variant_name,
                matched=is_matched,
                cohort=cohort_name,
                run_name=run_dir.name,
                seen_fit_models=seen_fit_models,
            )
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
    args = p.parse_args(argv)

    cfg = load_yaml_config(Path(args.config).expanduser().resolve())
    if "kinds" in cfg:
        raise ValueError("Specify 'kinds' inside 'selection' in the config, not at top level.")
    selection: dict[str, Any] = dict(cfg.get("selection") or {})
    if args.selection_config is not None:
        selection.update(load_yaml_config(Path(args.selection_config).expanduser().resolve()) or {})

    return extract_decoding_runs(
        variants=dict(cfg["variants"]),
        participants_tsv=args.participants_tsv,
        output_dir=args.output_dir,
        results_root=args.results_root,
        selection=selection,
        within_child_targets=cfg.get("within_child_targets", ("condition_separation",)),
    )


def cli() -> None:
    """Console entry point registered as ``eeg-decoding-extract``."""
    main()


if __name__ == "__main__":
    cli()
