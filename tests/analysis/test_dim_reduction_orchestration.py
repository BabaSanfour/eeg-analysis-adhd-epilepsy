"""Multi-mode orchestration and budgeting for 2D/3D dimensionality reduction."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from coco_pipe.io import DataContainer
from joblib.parallel import get_active_backend

import eeg_adhd_epilepsy.analysis.dimensionality_reduction as dim_reduction
from eeg_adhd_epilepsy.analysis.utils.dim_reduction import (
    build_and_validate_mode_specs,
    build_output_root,
    group_fit_requests,
)
from eeg_adhd_epilepsy.io.bids import ResultStage, get_results_root
from eeg_adhd_epilepsy.reports._common import AlignmentDiagnosticsSpec


def test_dim_reduction_derivative_root_relocates_existing_run_namespace(tmp_path):
    bids_root = tmp_path / "project" / "BIDS"
    scratch_root = tmp_path / "scratch" / "BIDS" / "derivatives" / "dim_reduction"
    common = {
        "input_mode": "raw",
        "embedding_model_key": None,
        "run_config_hash": "unchanged123",
        "run_label": "Relocation Cohort",
    }

    default_args = SimpleNamespace(**common, derivative_root=None)
    relocated_args = SimpleNamespace(**common, derivative_root=str(scratch_root))
    default_output = build_output_root(bids_root, default_args, "flat", "subject")
    relocated_output = build_output_root(bids_root, relocated_args, "flat", "subject")

    assert relocated_output == scratch_root / default_output.parent.name / default_output.name
    assert relocated_output.name == default_output.name


def _mode_args(analysis_modes, *, input_mode, representation=None):
    return SimpleNamespace(
        analysis_modes=analysis_modes,
        input_mode=input_mode,
        representation=representation,
    )


def test_build_mode_specs_from_analysis_modes_mapping():
    specs, _ = build_and_validate_mode_specs(
        _mode_args(
            {
                "flat": {"PCA": [2, 3], "UMAP": [2, 3]},
                "feature": {"PCA": [2, 3]},
            },
            input_mode="descriptors",
            representation="features",
        )
    )
    assert list(specs) == ["flat", "feature"]
    assert specs["flat"] == {"PCA": [2, 3], "UMAP": [2, 3]}
    assert specs["feature"] == {"PCA": [2, 3]}


def test_build_mode_specs_requires_n_components_per_reducer():
    with pytest.raises(ValueError, match="must map reducers to n_components"):
        build_and_validate_mode_specs(_mode_args({"flat": {"PCA": []}}, input_mode="descriptors"))


def test_build_mode_specs_requires_a_source():
    with pytest.raises(ValueError, match="analysis_modes"):
        build_and_validate_mode_specs(_mode_args(None, input_mode="raw"))


def test_resolve_mode_tasks_raw_uses_top_level_representation():
    _, tasks = build_and_validate_mode_specs(
        _mode_args(
            {"flat": {"PCA": [2]}, "sensor": {"PCA": [2]}},
            input_mode="raw",
            representation="recording",
        )
    )
    assert tasks == [("flat", "recording"), ("sensor", "recording")]


def test_resolve_mode_tasks_descriptors_share_representation():
    _, tasks = build_and_validate_mode_specs(
        _mode_args(
            {"flat": {"PCA": [2]}, "family": {"PCA": [2]}, "sensor": {"PCA": [2]}},
            input_mode="descriptors",
            representation="features",
        )
    )
    assert tasks == [("flat", "features"), ("family", "features"), ("sensor", "features")]


def test_validate_rejects_descriptor_mode_on_raw():
    with pytest.raises(ValueError, match="descriptor inputs"):
        build_and_validate_mode_specs(
            _mode_args({"family": {"PCA": [2]}}, input_mode="raw", representation="recording")
        )


def test_validate_raw_axes_are_independent():
    for representation in ("epoch", "recording"):
        _, tasks = build_and_validate_mode_specs(
            _mode_args(
                {"flat": {"PCA": [2]}, "sensor": {"PCA": [2]}},
                input_mode="raw",
                representation=representation,
            )
        )
        assert tasks == [("flat", representation), ("sensor", representation)]
    with pytest.raises(ValueError, match="epoch.*recording"):
        build_and_validate_mode_specs(
            _mode_args({"sensor": {"PCA": [2]}}, input_mode="raw", representation="subject")
        )


def test_validate_foundation_flat_only():
    with pytest.raises(ValueError, match="flat"):
        build_and_validate_mode_specs(
            _mode_args(
                {"sensor": {"PCA": [2]}},
                input_mode="foundation_embeddings",
                representation="foundation_recording",
            )
        )


def test_dim_reduction_batches_use_thread_backend_for_parallel_work():
    def worker(task):
        return get_active_backend()[0].__class__.__name__, task

    records = list(dim_reduction._iter_shared_memory_batch([1, 2], worker, max_workers=2))
    assert sorted(records) == [("ThreadingBackend", 1), ("ThreadingBackend", 2)]


def test_reducers_are_seeded_and_umap_single_threaded_by_default():
    args = dim_reduction._run_args_from_config({})
    assert args.reducer_params == {
        "UMAP": {"n_jobs": 1, "random_state": 42},
        "PCA": {"random_state": 42},
    }


def test_bulk_inventory_update_upserts_many_records_with_one_write(tmp_path, monkeypatch):
    path = tmp_path / "fit_runs.json"
    path.write_text(json.dumps([{"fit_id": "fit-1", "status": "old"}]))
    writes = []
    real_write_json = dim_reduction.write_json

    def counting_write_json(output_path, payload, **kwargs):
        writes.append((output_path, payload))
        return real_write_json(output_path, payload, **kwargs)

    monkeypatch.setattr(dim_reduction, "write_json", counting_write_json)
    dim_reduction._update_runs_bulk(
        path,
        [
            {"fit_id": "fit-1", "status": "success"},
            {"fit_id": "fit-2", "status": "success"},
        ],
        key_fields=("fit_id",),
    )

    assert len(writes) == 1
    assert json.loads(path.read_text()) == [
        {"fit_id": "fit-1", "status": "success"},
        {"fit_id": "fit-2", "status": "success"},
    ]


def test_alignment_diagnostics_spec_requires_explicit_identity():
    with pytest.raises(ValueError, match="exact non-empty base model key"):
        AlignmentDiagnosticsSpec(
            base_model_key="",
            cohort_name="cohortX",
            population="clinical_task_subset",
            root=Path("variance_diagnostics"),
            desc="base",
        )

    with pytest.raises(ValueError, match="explicit cohort_name and population"):
        AlignmentDiagnosticsSpec(
            base_model_key="demo",
            cohort_name="",
            population="clinical_task_subset",
            root=Path("variance_diagnostics"),
            desc="base",
        )


def _synthetic_descriptor_container():
    n_obs = 12
    rng = np.random.default_rng(0)
    diagnosis = np.array(["ADHD"] * 6 + ["Control"] * 6, dtype=object)
    return DataContainer(
        X=rng.normal(size=(n_obs, 4)),
        dims=("obs", "feature"),
        coords={
            "feature": np.asarray(
                [
                    "band_alpha_ch-Fz",
                    "complexity_sampen_ch-Fz",
                    "band_alpha_ch-Cz",
                    "complexity_sampen_ch-Cz",
                ],
                dtype=object,
            ),
            "feature_family": np.asarray(
                ["band", "complexity", "band", "complexity"], dtype=object
            ),
            "feature_channel": np.asarray(["Fz", "Fz", "Cz", "Cz"], dtype=object),
            "feature_measure": np.asarray(["alpha", "sampen", "alpha", "sampen"], dtype=object),
            "study_id": np.asarray([f"{i:04d}" for i in range(1, n_obs + 1)], dtype=object),
            "condition": np.asarray(["EO_baseline"] * n_obs, dtype=object),
            "combined_diagnosis": diagnosis,
            "patient_group_id": np.asarray(list(range(10, 10 + n_obs)), dtype=object),
        },
        ids=np.asarray([f"{i:04d}_ses-01_run-01" for i in range(1, n_obs + 1)], dtype=object),
        meta={"loaded_obs": n_obs},
    )


def _smoke_run(
    tmp_path, monkeypatch, *, conditions="[EO_baseline]", run_pooled="false", extra_analysis=""
):
    bids_root = tmp_path / "BIDS"
    bids_root.mkdir(exist_ok=True)
    reports_root = tmp_path / "reports"
    metadata = tmp_path / "participants.tsv"
    pd.DataFrame({"participant_id": [f"sub-{i:04d}" for i in range(1, 7)]}).to_csv(
        metadata, sep="\t", index=False
    )
    cohort = tmp_path / "cohort.yaml"
    cohort.write_text(
        "dataset_name: smoke\n"
        "subject_col: participant_id\n"
        f"conditions: {conditions}\n"
        f"run_pooled: {run_pooled}\n"
        "evals:\n"
        "  - name: med_adhd_vs_ctrl\n"
        "    target_col: combined_diagnosis\n"
        "    group_col: patient_group_id\n"
        "    label_map: {Control: '0', ADHD: '1'}\n",
        encoding="utf-8",
    )
    analysis = tmp_path / "analysis.yaml"
    analysis.write_text(
        "input_mode: descriptors\n"
        "analysis_modes:\n"
        "  flat: {PCA: [2, 3], UMAP: [2, 3]}\n"
        "  family: {PCA: [2]}\n"
        f"descriptor_table_path: {tmp_path / 'features.parquet'}\n"
        "qc: {}\n" + extra_analysis,
        encoding="utf-8",
    )
    load_calls = {"n": 0}

    def fake_build_dataset(args, meta_df, condition, target_col=None, **kwargs):
        load_calls["n"] += 1
        return _synthetic_descriptor_container()

    monkeypatch.setattr(dim_reduction, "build_dataset", fake_build_dataset)
    monkeypatch.setattr(
        dim_reduction,
        "generate_dataset_report",
        lambda **kwargs: SimpleNamespace(save=lambda path: path.write_text("ok")),
    )
    argv = [
        "dimensionality_reduction",
        "--bids_root",
        str(bids_root),
        "--metadata",
        str(metadata),
        "--reports_root",
        str(reports_root),
        "--cohort_config",
        str(cohort),
        "--analysis_config",
        str(analysis),
        "--n_jobs",
        "1",
    ]
    return argv, bids_root, reports_root, load_calls


def test_main_fits_2d_3d_modes_without_evals(tmp_path, monkeypatch, caplog):
    argv, bids_root, reports_root, load_calls = _smoke_run(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.argv", argv)
    caplog.set_level(logging.INFO)
    dim_reduction.main()

    assert load_calls["n"] == 1

    dim_root = get_results_root(bids_root, ResultStage.DIM_REDUCTION)
    fit_inventories = list(dim_root.rglob("fit_runs.json"))
    assert len(fit_inventories) == 2
    assert list(dim_root.rglob("eval_runs*.json")) == []
    assert list(reports_root.rglob("*_rollup_leaderboard.html")) == []

    reducer_sets = []
    ncomp_by_mode: dict[str, set[int]] = {}
    for path in fit_inventories:
        records = json.loads(path.read_text(encoding="utf-8"))
        reducer_sets.append({record.get("reducer") for record in records})
        for record in records:
            assert record.get("status") == "success"
            assert record.get("trustworthiness") is None or np.isnan(record["trustworthiness"])
            ncomp_by_mode.setdefault(record["analysis_mode"], set()).add(
                int(record["n_components"])
            )
    assert sorted(reducer_sets, key=len) == [{"PCA"}, {"PCA", "UMAP"}]
    assert ncomp_by_mode["flat"] == {2, 3}
    assert ncomp_by_mode["family"] == {2}
    assert "Completed fit" in caplog.text
    assert "Completed eval" not in caplog.text


def test_umap_pca_components_fits_umap_on_the_leading_components(tmp_path, monkeypatch):
    argv, bids_root, _, _ = _smoke_run(
        tmp_path, monkeypatch, extra_analysis="reducer_params:\n  UMAP: {pca_components: 2}\n"
    )
    monkeypatch.setattr("sys.argv", argv)
    dim_reduction.main()

    dim_root = get_results_root(bids_root, ResultStage.DIM_REDUCTION)
    records = [
        record
        for path in dim_root.rglob("fit_runs.json")
        for record in json.loads(path.read_text(encoding="utf-8"))
        if record["analysis_mode"] == "flat"
    ]
    shapes = {r["reducer"]: r["container_signature"]["matrix_shape"] for r in records}
    assert shapes == {"PCA": [12, 4], "UMAP": [12, 2]}
    assert all(r["status"] == "success" for r in records)


def test_scope_jobs_share_a_run_and_the_reports_run_merges_them(tmp_path, monkeypatch):
    argv, bids_root, _, _ = _smoke_run(
        tmp_path, monkeypatch, conditions="[EO_baseline, EC_baseline]", run_pooled="true"
    )
    for extra in (
        ["--scope", "EO_baseline"],
        ["--scope", "EC_baseline"],
        ["--scope", "pooled_all"],
    ):
        monkeypatch.setattr("sys.argv", [*argv, *extra])
        dim_reduction.main()
    runs = get_results_root(bids_root, ResultStage.DIM_REDUCTION)
    flat = next(path for path in runs.rglob("runs") if "_flat_" in str(path))
    assert sorted(path.name for path in flat.glob("fit_runs*.json")) == [
        "fit_runs_EC_baseline.json",
        "fit_runs_EO_baseline.json",
        "fit_runs_pooled_all.json",
    ]
    monkeypatch.setattr("sys.argv", [*argv, "--reports-only"])
    dim_reduction.main()
    merged = json.loads((flat / "fit_runs.json").read_text(encoding="utf-8"))
    assert {record["condition"] for record in merged} == {
        "EO_baseline",
        "EC_baseline",
        "pooled_all",
    }
    summary = json.loads((flat / "run_summary.json").read_text(encoding="utf-8"))
    stats = summary["dataset_stats"]
    assert {stat["condition"] for stat in stats} == {"EO_baseline", "EC_baseline", "pooled_all"}


def test_a_failed_scope_keeps_the_run_partial_until_it_reruns(tmp_path, monkeypatch):
    argv, bids_root, _, _ = _smoke_run(
        tmp_path, monkeypatch, conditions="[EO_baseline, EC_baseline]", run_pooled="true"
    )
    pool = dim_reduction.pool_containers

    def broken_pool(containers):
        raise MemoryError("pooled scope died")

    for scope in ("EO_baseline", "EC_baseline", "pooled_all"):
        monkeypatch.setattr("sys.argv", [*argv, "--scope", scope])
        if scope == "pooled_all":
            monkeypatch.setattr(dim_reduction, "pool_containers", broken_pool)
            with pytest.raises(RuntimeError, match="tasks failed"):
                dim_reduction.main()  # the job exits non-zero
            monkeypatch.setattr(dim_reduction, "pool_containers", pool)
        else:
            dim_reduction.main()
    runs = get_results_root(bids_root, ResultStage.DIM_REDUCTION)
    flat = next(path for path in runs.rglob("runs") if "_flat_" in str(path)).parent
    monkeypatch.setattr("sys.argv", [*argv, "--reports-only"])
    dim_reduction.main()
    assert (flat / "_RUN_PARTIAL").exists() and not (flat / "_RUN_SUCCESS").exists()

    # the scope reruns: its failure record goes, the run is complete again
    monkeypatch.setattr("sys.argv", [*argv, "--scope", "pooled_all"])
    dim_reduction.main()
    assert not (flat / "_RUN_PARTIAL").exists()  # a scope job reopens the run
    monkeypatch.setattr("sys.argv", [*argv, "--reports-only"])
    dim_reduction.main()
    assert (flat / "_RUN_SUCCESS").exists()


def _fit_request(reducer, n_components):
    return {
        "fit_payload": {
            "scope": "condition",
            "condition": "EO_baseline",
            "unit_key": "all",
            "reducer": reducer,
            "n_components": n_components,
        }
    }


def test_group_fit_requests_splits_non_nested_reducer_sweep():
    requests = [
        _fit_request("PCA", 2),
        _fit_request("PCA", 3),
        _fit_request("UMAP", 2),
        _fit_request("UMAP", 3),
    ]
    groups = group_fit_requests(requests)
    sizes = sorted(len(group) for group in groups)
    assert sizes == [1, 1, 2]
    pca_groups = [g for g in groups if g[0]["fit_payload"]["reducer"] == "PCA"]
    umap_groups = [g for g in groups if g[0]["fit_payload"]["reducer"] == "UMAP"]
    assert len(pca_groups) == 1 and len(pca_groups[0]) == 2
    assert len(umap_groups) == 2 and all(len(g) == 1 for g in umap_groups)


def test_matched_pooled_scope_keeps_the_children_of_every_condition():
    def container(children):
        return DataContainer(
            X=np.zeros((len(children), 1)),
            dims=("obs", "feature"),
            coords={"subject": np.asarray(children, dtype=object)},
        )

    eo, ec = dim_reduction._children_in_all(
        [container(["a", "a", "b", "c"]), container(["b", "c", "c", "d"])], "subject"
    )

    assert list(eo.coords["subject"]) == ["b", "c"]
    assert list(ec.coords["subject"]) == ["b", "c", "c"]
