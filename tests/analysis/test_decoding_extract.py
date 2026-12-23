"""Focused public-behaviour tests for decoding sweep extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from eeg_adhd_epilepsy.analysis.decoding_extract import (
    extract_decoding_runs,
    prediction_cell_path,
    qualify_fit_name,
    select_decoding_analyses,
)
from eeg_adhd_epilepsy.analysis.decoding_extract import main as extract_cli_main
from eeg_adhd_epilepsy.analysis.decoding_summary import (
    build_decoding_figure_inputs,
    build_medication_chance_tables,
    build_score_matrix,
)

_MATCHED_COLS = "fit Model Group match_pair Group_id y_true y_proba_0 y_proba_1".split()
_UNMATCHED_COLS = "fit Model Group group_id y_true y_proba_0 y_proba_1".split()


def _write_participants(path: Path, n_pairs: int = 6) -> Path:
    rows = [
        {
            "participant_id": f"sub-{2 * p + adhd + 1:04d}",
            "patient_group_id": 100 + 2 * p + adhd,
            "age": 8.0 + p,
            "age_group": "5-8" if p < 2 else ("9-12" if p < 4 else "13-18"),
            "sex": "F" if p % 2 == 0 else "M",
            "adhd": adhd,
            "epilepsy": 0,
            "autism": 0,
            "asm_resistant": 0,
            "psychostimulant": adhd,
            "psychostimulant_category": "methylphenidate" if adhd else "no psychostimulant",
        }
        for p in range(n_pairs)
        for adhd in (0, 1)
    ]
    rows.append({**rows[0], "participant_id": f"sub-{2 * n_pairs + 1:04d}", "age": 9.0})
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    return path


def _fit_record(
    *,
    fit: str,
    model: str | None = "logreg",
    scope: str = "EC_baseline",
    target: str = "med_adhd_vs_ctrl",
    status: str = "success",
    reason: str | None = None,
) -> dict[str, Any]:
    ok = status == "success"
    rec: dict[str, Any] = {
        "scope": scope,
        "target": target,
        "analysis_mode": "flat",
        "unit_name": "all",
        "family": None,
        "subfamily": None,
        "selection_mode": "baseline",
        "reduction_mode": "all_dimensions",
        "primary": True,
        "model": model,
        "status": status,
        "n_samples": 24,
        "n_groups": 12,
        "roc_auc_mean": 0.75 if ok else np.nan,
        "roc_auc_std": 0.05 if ok else np.nan,
        "balanced_accuracy_mean": 0.70 if ok else np.nan,
        "balanced_accuracy_std": 0.04 if ok else np.nan,
        "accuracy_mean": 0.72 if ok else np.nan,
        "p_value": 0.05 if ok else np.nan,
        "fit": fit,
    }
    if reason is not None:
        rec["reason"] = reason
    return rec


def _write_sweep_run(
    run_dir: Path,
    *,
    records: list[dict[str, Any]],
    preds: pd.DataFrame | None,
    representation: str = "epoch",
    marker: str | None = "_SUCCESS",
    run_summary: dict[str, Any] | None = None,
) -> Path:
    (run_dir / "runs").mkdir(parents=True, exist_ok=True)
    (run_dir / "runs" / "sweep_runs.json").write_text(json.dumps(records), encoding="utf-8")
    (run_dir / "config_used.yaml").write_text(
        yaml.safe_dump({"representation": representation}), encoding="utf-8"
    )
    if preds is not None:
        preds.to_parquet(run_dir / "predictions.parquet", index=False)
    if marker is not None:
        (run_dir / marker).write_text("", encoding="utf-8")
    if run_summary is not None:
        (run_dir / "runs" / "run_summary.json").write_text(
            json.dumps(run_summary), encoding="utf-8"
        )
    return run_dir


def _paired_window_preds(
    fit: str, *, n_pairs: int = 6, matched: bool = False, shift: float = 0.0
) -> pd.DataFrame:
    rows = []
    for p in range(n_pairs):
        for y in (0, 1):
            gid = str(100 + 2 * p + y)
            pair_id = f"pair_{p:05d}" if matched else gid
            for delta in (-0.10, 0.10):
                p1 = float(np.clip((0.75 if y == 1 else 0.25) + shift + delta, 0.01, 0.99))
                row = (
                    [fit, "logreg", pair_id, pair_id, gid] if matched else [fit, "logreg", gid, gid]
                )
                rows.append([*row, y, 1.0 - p1, p1])
    return pd.DataFrame(rows, columns=_MATCHED_COLS if matched else _UNMATCHED_COLS)


@pytest.mark.unit
def test_same_fit_name_across_runs_stays_separate_and_failed_fits_kept(tmp_path):
    participants = _write_participants(tmp_path / "participants.tsv")
    raw_fit, cohort = (
        "artifacts/fits/fit_EC_baseline_med_adhd_vs_ctrl_flat",
        "pooled_01_all_subjects_total",
    )
    cdir = tmp_path / "decoding_base" / cohort

    _write_sweep_run(
        cdir / "descriptors_cfg-epoch01",
        records=[
            _fit_record(fit=raw_fit),
            _fit_record(fit="artifacts/fits/fit_fail", model=None, status="failed", reason="err"),
        ],
        preds=_paired_window_preds(raw_fit, shift=0.05),
        representation="epoch",
    )
    _write_sweep_run(
        cdir / "descriptors_cfg-rec01",
        records=[_fit_record(fit=raw_fit)],
        preds=_paired_window_preds(raw_fit, shift=-0.05),
        representation="recording",
    )

    fits_p, preds_dir = extract_decoding_runs(
        variants={"base": tmp_path / "decoding_base"},
        participants_tsv=participants,
        output_dir=tmp_path / "out",
    )
    fits_df = pd.read_parquet(fits_p)
    assert len(fits_df) == 3 and set(fits_df["status"]) == {"success", "failed"}
    succ_fits = fits_df.loc[fits_df["status"] == "success", "fit"].tolist()
    assert succ_fits == [
        qualify_fit_name(variant="base", matched=False, cohort=cohort, run=run, fit=raw_fit)
        for run in ("descriptors_cfg-epoch01", "descriptors_cfg-rec01")
    ]
    cell_p = prediction_cell_path(
        preds_dir,
        cohort=cohort,
        target="med_adhd_vs_ctrl",
        matched=False,
        scope="EC_baseline",
        kind="descriptors",
    )
    assert set(pd.read_parquet(cell_p)["fit"].unique()) == set(succ_fits)

    _write_sweep_run(
        tmp_path / "dup" / "decoding_base" / cohort / "descriptors_cfg-dup",
        records=[_fit_record(fit=raw_fit), _fit_record(fit=raw_fit)],
        preds=_paired_window_preds(raw_fit),
    )
    with pytest.raises(ValueError, match="Duplicate"):
        extract_decoding_runs(
            variants={"base": tmp_path / "dup" / "decoding_base"},
            participants_tsv=participants,
            output_dir=tmp_path / "dup_out",
        )


@pytest.mark.unit
def test_windows_averaged_per_child_matched_pairs_preserved_and_eye_state_kept(tmp_path):
    participants = _write_participants(tmp_path / "participants.tsv", n_pairs=4)
    cohort, fit_dx, fit_eye = (
        "pooled_01_all_subjects_total",
        "artifacts/fits/fit_dx",
        "artifacts/fits/fit_eye",
    )
    run_dir = tmp_path / "decoding_base" / f"{cohort}_matched" / "descriptors_cfg-001"
    rows = [
        [fit_dx, "logreg", "pair_00000", "pair_00000", "sub-0001", 0, 0.90, 0.10],
        [fit_dx, "logreg", "pair_00000", "pair_00000", "sub-0009", 0, 0.70, 0.30],
        [fit_dx, "logreg", "pair_00000", "pair_00000", "101", 1, 0.20, 0.80],
        [fit_dx, "logreg", "pair_00001", "pair_00001", "102", 0, 0.60, 0.40],
        [fit_eye, "logreg", "pair_00000", "pair_00000", "100", 0, 0.90, 0.10],
        [fit_eye, "logreg", "pair_00000", "pair_00000", "100", 0, 0.70, 0.30],
        [fit_eye, "logreg", "pair_00000", "pair_00000", "100", 1, 0.10, 0.90],
        [fit_eye, "logreg", "pair_00000", "pair_00000", "101", 0, 0.80, 0.20],
        [fit_eye, "logreg", "pair_00000", "pair_00000", "101", 1, 0.20, 0.80],
    ]
    _write_sweep_run(
        run_dir,
        records=[
            _fit_record(fit=fit_dx, target="med_adhd_vs_ctrl"),
            _fit_record(fit=fit_eye, scope="pooled", target="condition_separation"),
        ],
        preds=pd.DataFrame(rows, columns=_MATCHED_COLS),
    )

    _, preds_dir = extract_decoding_runs(
        variants={"base": tmp_path / "decoding_base"},
        participants_tsv=participants,
        output_dir=tmp_path / "out",
    )
    dx_df = pd.read_parquet(
        prediction_cell_path(
            preds_dir,
            cohort=cohort,
            target="med_adhd_vs_ctrl",
            matched=True,
            scope="EC_baseline",
            kind="descriptors",
        )
    )
    assert dx_df["y_proba_0"].dtype == np.float64 and dx_df["y_proba_1"].dtype == np.float64
    dx_by_child = dx_df.set_index("Group_id")
    assert len(dx_by_child) == 3
    assert dx_by_child.loc["100", "y_proba_1"] == pytest.approx(0.20)
    assert dx_by_child.loc["100", "Group"] == "pair_00000"
    assert dx_by_child.loc["102", "Group"] == "pair_00001"

    eye_df = pd.read_parquet(
        prediction_cell_path(
            preds_dir,
            cohort=cohort,
            target="condition_separation",
            matched=True,
            scope="pooled",
            kind="descriptors",
        )
    )
    assert len(eye_df) == 4 and set(eye_df["inference_unit"]) == {
        "100_0",
        "100_1",
        "101_0",
        "101_1",
    }
    assert eye_df.loc[eye_df["inference_unit"] == "100_0", "y_proba_1"].iat[0] == pytest.approx(
        0.20
    )


@pytest.mark.unit
@pytest.mark.parametrize("bad_id", ["99999", "sub-9999"])
def test_unknown_child_raises(tmp_path, bad_id):
    participants = _write_participants(tmp_path / "participants.tsv", n_pairs=2)
    fit = "artifacts/fits/fit_dx"
    preds = pd.DataFrame(
        [[fit, "logreg", "100", "100", 0, 0.8, 0.2], [fit, "logreg", bad_id, bad_id, 1, 0.2, 0.8]],
        columns=_UNMATCHED_COLS,
    )
    _write_sweep_run(
        tmp_path / "decoding_base" / "pooled_01_all_subjects_total" / "descriptors_cfg-001",
        records=[_fit_record(fit=fit)],
        preds=preds,
    )
    with pytest.raises(ValueError, match="Unknown child"):
        extract_decoding_runs(
            variants={"base": tmp_path / "decoding_base"},
            participants_tsv=participants,
            output_dir=tmp_path / "out",
        )


@pytest.mark.unit
def test_two_labels_for_one_child_raises(tmp_path):
    participants = _write_participants(tmp_path / "participants.tsv", n_pairs=2)
    fit = "artifacts/fits/fit_dx"
    preds = pd.DataFrame(
        [
            [fit, "logreg", "100", "100", 0, 0.8, 0.2],
            [fit, "logreg", "100", "100", 1, 0.2, 0.8],
            [fit, "logreg", "101", "101", 1, 0.1, 0.9],
        ],
        columns=_UNMATCHED_COLS,
    )
    _write_sweep_run(
        tmp_path / "decoding_base" / "pooled_01_all_subjects_total" / "descriptors_cfg-001",
        records=[_fit_record(fit=fit)],
        preds=preds,
    )
    with pytest.raises(ValueError, match="target varies"):
        extract_decoding_runs(
            variants={"base": tmp_path / "decoding_base"},
            participants_tsv=participants,
            output_dir=tmp_path / "out",
        )


@pytest.mark.unit
def test_missing_marker_predictions_or_nonempty_output_raises(tmp_path):
    participants = _write_participants(tmp_path / "participants.tsv", n_pairs=2)
    fit = "artifacts/fits/fit_dx"

    no_marker = tmp_path / "no_marker" / "decoding_base"
    _write_sweep_run(
        no_marker / "pooled_01_all_subjects_total" / "descriptors_cfg-001",
        records=[_fit_record(fit=fit)],
        preds=_paired_window_preds(fit, n_pairs=2),
        marker=None,
    )
    with pytest.raises(RuntimeError, match="_SUCCESS or _PARTIAL"):
        extract_decoding_runs(
            variants={"base": no_marker}, participants_tsv=participants, output_dir=tmp_path / "o1"
        )

    no_pred = tmp_path / "no_pred" / "decoding_base"
    _write_sweep_run(
        no_pred / "pooled_01_all_subjects_total" / "descriptors_cfg-001",
        records=[_fit_record(fit=fit)],
        preds=None,
        marker="_SUCCESS",
    )
    with pytest.raises(FileNotFoundError, match="predictions"):
        extract_decoding_runs(
            variants={"base": no_pred}, participants_tsv=participants, output_dir=tmp_path / "o2"
        )

    stale_out = tmp_path / "stale_out"
    (stale_out / "predictions").mkdir(parents=True)
    (stale_out / "predictions" / "old.parquet").write_bytes(b"stale")
    with pytest.raises(FileExistsError, match="non-empty"):
        extract_decoding_runs(
            variants={"base": no_pred}, participants_tsv=participants, output_dir=stale_out
        )


@pytest.mark.unit
def test_accepted_partial_run_keeps_failed_rows_and_extracts_predictions(tmp_path):
    participants = _write_participants(tmp_path / "participants.tsv", n_pairs=4)
    fit_ok, fit_fail = "artifacts/fits/fit_ok", "artifacts/fits/fit_sex_fail"
    cohort = "medunmed_03_no_autism_age_5-8"
    _write_sweep_run(
        tmp_path / "decoding_base" / f"{cohort}_matched" / "descriptors_cfg-p01",
        records=[
            _fit_record(fit=fit_ok, target="med_adhd_vs_ctrl"),
            _fit_record(
                fit=fit_fail, target="sex_separation", status="failed", reason="only one class"
            ),
        ],
        preds=_paired_window_preds(fit_ok, n_pairs=4, matched=True),
        marker="_PARTIAL",
        run_summary={
            "status": "PARTIAL",
            "unit_total": 2,
            "unit_success": 1,
            "unit_failed": 2,
            "primary_success": True,
            "skipped": [{"target": "age_separation", "reason": "too few groups"}],
        },
    )

    fits_p, preds_dir = extract_decoding_runs(
        variants={"base": tmp_path / "decoding_base"},
        participants_tsv=participants,
        output_dir=tmp_path / "out_all",
    )
    fits_df = pd.read_parquet(fits_p)
    assert len(fits_df) == 2
    assert fits_df.loc[fits_df["status"] == "failed", "reason"].tolist() == ["only one class"]
    cell_p = prediction_cell_path(
        preds_dir,
        cohort=cohort,
        target="med_adhd_vs_ctrl",
        matched=True,
        scope="EC_baseline",
        kind="descriptors",
    )
    assert len(pd.read_parquet(cell_p)) == 8

    # Accounting checks unfiltered sweep results even when selection narrows targets.
    fits_sub, _ = extract_decoding_runs(
        variants={"base": tmp_path / "decoding_base"},
        participants_tsv=participants,
        output_dir=tmp_path / "out_filtered",
        selection={"targets": ["med_adhd_vs_ctrl"]},
    )
    assert pd.read_parquet(fits_sub)["target"].tolist() == ["med_adhd_vs_ctrl"]


@pytest.mark.unit
def test_interrupted_partial_run_raises(tmp_path):
    participants = _write_participants(tmp_path / "participants.tsv", n_pairs=2)
    fit = "artifacts/fits/fit_dx"

    no_summary = tmp_path / "no_summary" / "decoding_base"
    _write_sweep_run(
        no_summary / "pooled_01_all_subjects_total" / "descriptors_cfg-001",
        records=[_fit_record(fit=fit)],
        preds=_paired_window_preds(fit, n_pairs=2),
        marker="_PARTIAL",
        run_summary=None,
    )
    with pytest.raises(RuntimeError, match="run_summary.json"):
        extract_decoding_runs(
            variants={"base": no_summary}, participants_tsv=participants, output_dir=tmp_path / "o1"
        )

    bad_counts = tmp_path / "bad_counts" / "decoding_base"
    _write_sweep_run(
        bad_counts / "pooled_01_all_subjects_total" / "descriptors_cfg-001",
        records=[_fit_record(fit=fit)],
        preds=_paired_window_preds(fit, n_pairs=2),
        marker="_PARTIAL",
        run_summary={
            "status": "PARTIAL",
            "unit_total": 1,
            "unit_success": 1,
            "unit_failed": 3,
            "skipped": [{"target": "age_separation", "reason": "too few groups"}],
        },
    )
    with pytest.raises(RuntimeError, match="accounting"):
        extract_decoding_runs(
            variants={"base": bad_counts}, participants_tsv=participants, output_dir=tmp_path / "o2"
        )


@pytest.mark.unit
def test_shared_selection_and_downstream_summary_integration(tmp_path, request):
    cfg_root = request.config.rootpath / "configs"
    summary_cfg = yaml.safe_load((cfg_root / "analyses/decoding/summary.yaml").read_text()) | {
        "n_shuffles": 20,
        "ba_n_bootstrap": 5,
    }
    participants = _write_participants(tmp_path / "participants.tsv", n_pairs=6)
    results_root = tmp_path / "results"
    scopes = ("EC_baseline", "EO_baseline", "pooled")

    for cohort, matched in (
        ("pooled_01_all_subjects_total", False),
        ("mph_01_all_subjects_total", True),
        ("pooled_01_all_subjects_age_9-18", False),
    ):
        cdir = results_root / "decoding_base" / (f"{cohort}_matched" if matched else cohort)
        recs = [_fit_record(fit=f"artifacts/fits/fit_{sc}", scope=sc) for sc in scopes]
        preds = pd.concat(
            [
                _paired_window_preds(
                    f"artifacts/fits/fit_{sc}",
                    n_pairs=6,
                    matched=matched,
                    shift=0.10 if sc == "EO_baseline" else 0.0,
                )
                for sc in scopes
            ],
            ignore_index=True,
        )
        _write_sweep_run(cdir / "descriptors_cfg-001", records=recs, preds=preds)

    sample = pd.DataFrame(
        [
            {"cohort": "pooled_01_all_subjects_age_5-8", "matched": True, "n_children": 20},
            {"cohort": "pooled_01_all_subjects_age_9-18", "matched": True, "n_children": 20},
            {"cohort": "mph_01_all_subjects_female", "matched": False, "n_children": 10},
        ]
    )
    kept = select_decoding_analyses(
        sample,
        {"cohort_substrings": ["_age_"], "exclude_substrings": ["_age_9-18"], "min_children": 12},
    )
    assert kept["cohort"].tolist() == ["pooled_01_all_subjects_age_5-8"]
    assert len(select_decoding_analyses(sample, {"cohorts": None})) == 3
    for bad_sel in (
        {"bogus_key": ["x"]},
        {"cohorts": []},
        {"cohort_prefixes": []},
        {"matched": []},
    ):
        with pytest.raises(ValueError):
            select_decoding_analyses(sample, bad_sel)

    bad_cfg = tmp_path / "bad_extract.yaml"
    bad_cfg.write_text(
        yaml.safe_dump({"variants": {"base": "decoding_base"}, "kinds": ["descriptors"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="kinds"):
        extract_cli_main(
            [
                "--config",
                str(bad_cfg),
                "--participants-tsv",
                str(participants),
                "--results-root",
                str(results_root),
                "--output-dir",
                str(tmp_path / "bad_out"),
            ]
        )

    extract_cfg = tmp_path / "extract.yaml"
    extract_cfg.write_text(
        yaml.safe_dump(
            {"variants": {"base": "decoding_base"}, "selection": {"kinds": ["descriptors"]}}
        ),
        encoding="utf-8",
    )
    sel_cfg = tmp_path / "selection.yaml"
    sel_cfg.write_text(
        yaml.safe_dump(
            {
                "cohorts": ["pooled_01_all_subjects_total"],
                "targets": ["med_adhd_vs_ctrl"],
                "scopes": list(scopes),
            }
        ),
        encoding="utf-8",
    )
    fits_p, preds_dir = extract_cli_main(
        [
            "--config",
            str(extract_cfg),
            "--selection-config",
            str(sel_cfg),
            "--participants-tsv",
            str(participants),
            "--results-root",
            str(results_root),
            "--output-dir",
            str(tmp_path / "extracted_main"),
        ]
    )
    cell_files = sorted(preds_dir.glob("*.parquet"))
    assert len(cell_files) == 3

    fits_df = pd.read_parquet(fits_p)
    ec_fits = fits_df.loc[fits_df["scope"] == "EC_baseline"]
    ec_preds = pd.read_parquet(
        prediction_cell_path(
            preds_dir,
            cohort="pooled_01_all_subjects_total",
            target="med_adhd_vs_ctrl",
            matched=False,
            scope="EC_baseline",
            kind="descriptors",
        )
    )
    p_by_key = {
        (str(f), str(m)): part
        for (f, m), part in ec_preds.groupby([ec_preds["fit"], ec_preds["Model"]], sort=False)
    }
    da, meta = build_score_matrix(ec_fits, p_by_key, matched=False, within_child_targets=())
    assert da.shape == (1, 12) and len(meta) == 1

    combined_main = tmp_path / "main_preds.parquet"
    pd.concat([pd.read_parquet(p) for p in cell_files], ignore_index=True).to_parquet(
        combined_main, index=False
    )
    all_subs = [f"{i:04d}" for i in range(1, 13)]
    all_cids = [str(100 + i) for i in range(12)]
    fig_out = build_decoding_figure_inputs(
        fits_parquet=fits_p,
        predictions_parquet=combined_main,
        participants_tsv=participants,
        classical_config_yaml=cfg_root / "analyses/decoding/classical.yaml",
        output_dir=tmp_path / "fig_derived",
        group_specs=[
            {
                "group_key": "all",
                "cohort": "pooled_01_all_subjects_total",
                "target": "med_adhd_vs_ctrl",
            }
        ],
        raw_total=20,
        analysed_ids=all_cids,
        cohort_ids=all_cids,
        n_window_features=100,
        n_recording_features=200,
        summary_cfg=summary_cfg,
        ec_subjects=all_subs,
        eo_subjects=all_subs,
    )
    assert len(pd.read_parquet(fig_out["chance_summary"])) == 3

    med_fits_p, med_preds_dir = extract_decoding_runs(
        variants={"base": results_root / "decoding_base"},
        participants_tsv=participants,
        output_dir=tmp_path / "extracted_med",
        selection={
            "cohort_prefixes": ["mph_"],
            "targets": ["med_adhd_vs_ctrl"],
            "scopes": list(scopes),
            "kinds": ["descriptors"],
        },
    )
    combined_med = tmp_path / "med_preds.parquet"
    pd.concat(
        [pd.read_parquet(p) for p in sorted(med_preds_dir.glob("*.parquet"))], ignore_index=True
    ).to_parquet(combined_med, index=False)
    med_out = build_medication_chance_tables(
        fits_parquet=med_fits_p,
        predictions_parquet=combined_med,
        output_dir=tmp_path / "med_derived",
        summary_cfg=summary_cfg,
        required_scopes=scopes,
        cross_scope_cohorts=("mph_01_all_subjects_total",),
        cohort_prefixes=("mph_",),
        targets=("med_adhd_vs_ctrl",),
    )
    cross_df = pd.read_parquet(med_out["medication_cross_scope_chance"])
    assert len(cross_df) == 1 and cross_df["scope"].iat[0] == "best"
