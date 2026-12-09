import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from coco_pipe.decoding import read_sweep
from coco_pipe.io import (
    DataContainer,
)

from eeg_adhd_epilepsy.analysis import classical_decoding as decoding
from eeg_adhd_epilepsy.analysis.utils.decoding import build_classical_plan


def test_classical_empty_sweep_logging_summarizes_failures(tmp_path, caplog):
    failures = [
        {"reason": "ValueError: not enough classes"},
        {"reason": "ValueError: not enough classes"},
        {"reason": "RuntimeError: missing target"},
    ]

    caplog.set_level(logging.WARNING, logger=decoding.LOGGER.name)
    decoding._log_enumeration_failures(
        failures,
        unit_count=0,
        derivative_root=tmp_path,
    )

    assert "No classical decoding units were enumerated" in caplog.text
    assert "Enumeration skip x2: ValueError: not enough classes" in caplog.text
    assert str(tmp_path / "runs" / "run_summary.json") in caplog.text
    assert "skipped" in caplog.text


def test_classical_decoding_end_to_end_with_synthetic_container(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    n_groups = 10
    groups = np.repeat([f"p{idx:02d}" for idx in range(n_groups)], 2)
    labels = np.repeat(["Control"] * 5 + ["ADHD"] * 5, 2)
    X = rng.normal(size=(20, 6))
    X[:, 0] += (labels == "ADHD").astype(float) * 1.5
    container = DataContainer(
        X=X,
        dims=("obs", "feature"),
        coords={
            "feature": [f"band_theta_ch-F{idx}" for idx in range(6)],
            "combined_diagnosis": labels,
            "patient_group_id": groups,
            "subject": groups,
            "session": ["01"] * len(groups),
            "condition": ["EO_baseline"] * len(groups),
        },
        ids=np.array([f"r{idx:03d}" for idx in range(len(groups))]),
    )
    monkeypatch.setattr(decoding, "build_dataset", lambda *args, **kwargs: container)

    bids_root = tmp_path / "BIDS"
    bids_root.mkdir()
    config = {
        "bids_root": str(bids_root),
        "dataset_name": "synthetic",
        "input_mode": "descriptors",
        "subject_col": "subject",
        "session_col": "session",
        "group_col": "patient_group_id",
        "conditions": ["EO_baseline"],
        "run_pooled": False,
        "analysis_modes": ["flat"],
        "models": {
            "logreg_l1": {
                "estimator": "LogisticRegression",
                "analysis_modes": ["flat"],
                "params": {
                    "l1_ratio": 1.0,
                    "solver": "saga",
                    "class_weight": "balanced",
                    "max_iter": 1000,
                },
            }
        },
        "feature_selection": [{"name": "baseline", "method": "none"}],
        "metrics": ["accuracy", "balanced_accuracy", "roc_auc"],
        "evals": [
            {
                "name": "adhd",
                "target_col": "combined_diagnosis",
                "label_map": {"Control": "0", "ADHD": "1"},
                "positive_class": "1",
            }
        ],
        "cv": {"n_splits": 5},
        "chance_method": "binomial",
        "n_permutations": 5,
        "store_null_distribution": False,
        "n_jobs": 1,
        "random_state": 42,
        "verbose": False,
        "overwrite": False,
        "report_asset_urls": {
            "plotly": "about:blank",
            "tailwind": "about:blank",
            "pako": "about:blank",
        },
    }
    output = decoding.run(config)
    assert (output / "_SUCCESS").exists()
    assert not (output / "sweep_results.csv").exists()
    assert not (output / "failures.csv").exists()
    for table in ("predictions.parquet", "folds.parquet", "importances.parquet", "stats.parquet"):
        assert (output / table).is_file()
    assert not (output / "artifacts").exists()
    assert list(
        (tmp_path / "reports" / "summary" / "decoding" / "synthetic").glob(
            "descriptors_cfg-*/dataset_summary.html"
        )
    )
    assert (output.parent / "head_to_head_comparison.csv").exists()
    assert (
        tmp_path / "reports" / "summary" / "decoding" / "synthetic" / "head_to_head_comparison.html"
    ).exists()

    # dim_reduction-parity run tracking: runs/ inventory + summary.
    runs_dir = output / "runs"
    assert (runs_dir / "sweep_runs.json").exists()
    assert not (runs_dir / "leaderboard.json").exists()
    summary = json.loads((runs_dir / "run_summary.json").read_text())
    assert summary["status"] == "SUCCESS"
    assert summary["unit_success"] >= 1
    assert summary["run_variant"] == output.name

    # --reports-only reproduces reports from disk without refitting.
    result_mtime = (output / "predictions.parquet").stat().st_mtime_ns
    summary_html = next(
        (tmp_path / "reports" / "summary" / "decoding" / "synthetic").glob(
            "descriptors_cfg-*/dataset_summary.html"
        )
    )
    summary_html.unlink()
    decoding.run({**config, "reports_only": True})
    assert summary_html.exists()
    assert (output / "predictions.parquet").stat().st_mtime_ns == result_mtime

    resumed = decoding.run(config)
    resumed_sweep = read_sweep(resumed).results
    assert (resumed_sweep["reason"] == "resumed").all()
    assert (resumed / "_SUCCESS").exists()
    assert "p_value_fdr" in resumed_sweep.columns


def _compact_config(tmp_path, *, input_mode, analysis_modes):
    bids_root = tmp_path / "BIDS"
    bids_root.mkdir(parents=True)
    return {
        "bids_root": str(bids_root),
        "dataset_name": f"synthetic_{input_mode}",
        "input_mode": input_mode,
        "subject_col": "subject",
        "session_col": "session",
        "group_col": "patient_group_id",
        "conditions": ["EO_baseline"],
        "run_pooled": False,
        "analysis_modes": analysis_modes,
        "models": {
            "logreg": {
                "estimator": "LogisticRegression",
                "analysis_modes": analysis_modes,
                "params": {"max_iter": 200},
            }
        },
        "feature_selection": [{"name": "baseline", "method": "none"}],
        "metrics": ["accuracy"],
        "evals": [
            {
                "name": "adhd",
                "target_col": "combined_diagnosis",
                "label_map": {"Control": "0", "ADHD": "1"},
                "positive_class": "1",
            }
        ],
        "cv": {"n_splits": 2},
        "chance_method": "binomial",
        "n_permutations": 5,
        "store_null_distribution": False,
        "n_jobs": 1,
        "random_state": 42,
        "verbose": False,
        "overwrite": False,
        "report_asset_urls": {
            "plotly": "about:blank",
            "tailwind": "about:blank",
            "pako": "about:blank",
        },
    }


def _observation_coords():
    groups = np.repeat([f"p{idx:02d}" for idx in range(8)], 2)
    labels = np.repeat(["Control"] * 4 + ["ADHD"] * 4, 2)
    return (
        groups,
        labels,
        {
            "combined_diagnosis": labels,
            "patient_group_id": groups,
            "subject": groups,
            "session": ["01"] * len(groups),
            "condition": ["EO_baseline"] * len(groups),
        },
    )


def test_condition_separation_is_only_enumerated_for_pooled_scope(tmp_path):
    groups, _labels, coords = _observation_coords()
    container = DataContainer(
        X=np.ones((len(groups), 2)),
        dims=("obs", "feature"),
        coords={**coords, "feature": ["f1", "f2"]},
        ids=np.asarray([f"r{idx:03d}" for idx in range(len(groups))]),
    )
    config = _compact_config(
        tmp_path,
        input_mode="descriptors",
        analysis_modes=["flat"],
    )
    config["evals"] = [
        {
            "name": "condition_separation",
            "target_col": "condition",
            "group_col": "patient_group_id",
            "positive_class": "EC_baseline",
        }
    ]
    plan = build_classical_plan(config)

    failures: list = []
    units = decoding._classical_scope_units(
        plan,
        "EO_baseline",
        container,
        config=config,
        derivative_root=tmp_path,
        failures=failures,
    )

    assert units == []
    assert failures == []


def test_foundation_embedding_decoding_flat_mode(tmp_path, monkeypatch):
    groups, labels, coords = _observation_coords()
    rng = np.random.default_rng(11)
    X = rng.normal(size=(len(groups), 12))
    X[:, 0] += (labels == "ADHD").astype(float)
    container = DataContainer(
        X=X,
        dims=("obs", "feature"),
        coords={**coords, "feature": [f"embedding_{idx:04d}" for idx in range(12)]},
        ids=np.asarray([f"r{idx:03d}" for idx in range(len(groups))]),
    )
    load_calls = {"count": 0}

    def load_container(*args, **kwargs):
        load_calls["count"] += 1
        return container

    monkeypatch.setattr(decoding, "build_dataset", load_container)

    embedding_config = _compact_config(
        tmp_path / "embedding",
        input_mode="foundation_embeddings",
        analysis_modes=["flat"],
    )
    embedding_config["embedding_model_key"] = "demo"
    embedding_config["transforms"] = ["none", "leace"]
    embedding_config["transform_params"] = {"leace": {"condition_column": "condition"}}
    embedding_config["sample_weight"] = "group"  # each child counts once in a fold
    for defaulted_key in (
        "session_col",
        "verbose",
        "overwrite",
    ):
        embedding_config.pop(defaulted_key)
    embedding_output = decoding.run(embedding_config)
    embedding_sweep = read_sweep(embedding_output).results
    assert set(embedding_sweep["status"]) == {"success"}
    assert set(embedding_sweep["transform"]) == {"none", "leace"}
    # One load: none and fold-local leace share the raw vectors.
    assert load_calls["count"] == 1
    assert (embedding_output / "_SUCCESS").exists()
    assert (embedding_output.parent / "foundation_transform_comparison.csv").exists()
    assert (
        tmp_path
        / "embedding"
        / "reports"
        / "summary"
        / "decoding"
        / "synthetic_foundation_embeddings"
        / "foundation_transform_comparison.html"
    ).exists()


def test_foundation_embedding_decoding_rejects_nonflat_mode(tmp_path):
    config = _compact_config(
        tmp_path,
        input_mode="foundation_embeddings",
        analysis_modes=["flat", "sensor"],
    )
    with pytest.raises(ValueError, match="analysis_mode='sensor'"):
        build_classical_plan(config)


def test_foundation_plan_builds_transform_and_reduction_axes(tmp_path):
    config = _compact_config(
        tmp_path,
        input_mode="foundation_embeddings",
        analysis_modes=["flat"],
    )
    config["transforms"] = ["none", "leace"]
    config["transform_params"] = {"leace": {"eta2": 0.5, "condition_column": "condition"}}
    config["reducer"] = {"enabled": True, "n_components": 0.9}
    plan = build_classical_plan(config)
    assert plan.transforms == ["none", "leace"]
    assert plan.reducer_enabled
    with pytest.raises(ValueError, match="Unknown transforms"):
        build_classical_plan({**config, "transforms": ["none", "ea_mean"]})

    groups, _labels, coords = _observation_coords()
    container = DataContainer(
        X=np.random.default_rng(3).normal(size=(len(groups), 8)),
        dims=("obs", "feature"),
        coords={**coords, "feature": [f"e{i}" for i in range(8)]},
        ids=np.asarray([f"r{idx:03d}" for idx in range(len(groups))]),
    )
    failures: list = []
    units = decoding._classical_scope_units(
        plan,
        "EO_baseline",
        container,
        config=config,
        derivative_root=tmp_path,
        failures=failures,
    )
    assert failures == []
    assert len(units) == 4
    assert {unit.context["transform"] for unit in units} == {"none", "leace"}
    assert {unit.context["reduction_mode"] for unit in units} == {
        "all_dimensions",
        "pca",
    }
    leace = next(unit for unit in units if unit.context["transform"] == "leace")
    assert leace.experiment_config.erasure.enabled
    assert leace.experiment_config.erasure.condition_column == "condition"

    # a list of sizes: one mode each next to all dimensions, sizes as wide as the unit skipped;
    # feature selection stays on all_dimensions only and reduced units use the binomial chance test.
    config["reducer"] = {"enabled": True, "n_components": [2, 8, 0.9]}
    config["transforms"] = ["none"]
    config["chance_method"] = "permutation"
    config["feature_selection"] = [
        {"name": "baseline", "method": "none"},
        {"name": "sfs", "method": "sfs", "n_features": 2, "direction": "forward"},
    ]

    def scope_units(config):
        return decoding._classical_scope_units(
            build_classical_plan(config),
            "EO_baseline",
            container,
            config=config,
            derivative_root=tmp_path,
            failures=failures,
        )

    units = scope_units(config)
    reduced = [u for u in units if u.context["reduction_mode"] != "all_dimensions"]
    assert {
        u.context["reduction_mode"]: u.experiment_config.reducer.n_components for u in reduced
    } == {
        "pca_2": 2,
        "pca_0.9": 0.9,
    }
    assert all(u.context["selection_mode"] == "baseline" for u in reduced)
    assert all(
        u.experiment_config.statistical_assessment.chance.method == "binomial" for u in reduced
    )
    # reducer.analysis_modes limits the sizes to those modes
    config["reducer"]["analysis_modes"] = ["sensor"]
    assert {u.context["reduction_mode"] for u in scope_units(config)} == {"all_dimensions"}


def test_grouped_descriptor_sweeps(tmp_path, monkeypatch):
    groups, labels, coords = _observation_coords()
    rng = np.random.default_rng(15)
    X = rng.normal(size=(len(groups), 4))
    X[:, 0] += (labels == "ADHD").astype(float)
    container = DataContainer(
        X=X,
        dims=("obs", "feature"),
        coords={
            **coords,
            "feature": [
                "band_alpha_ch-Fz",
                "complexity_entropy_ch-Fz",
                "band_alpha_ch-Cz",
                "complexity_entropy_ch-Cz",
            ],
            "feature_family": ["band", "complexity", "band", "complexity"],
            "feature_channel": ["Fz", "Fz", "Cz", "Cz"],
            "feature_measure": ["alpha", "entropy", "alpha", "entropy"],
            "feature_subfamily": ["alpha", "entropy", "alpha", "entropy"],
            "feature_descriptor": ["alpha", "entropy", "alpha", "entropy"],
        },
        ids=np.asarray([f"r{idx:03d}" for idx in range(len(groups))]),
    )
    monkeypatch.setattr(decoding, "build_dataset", lambda *args, **kwargs: container)
    config = _compact_config(
        tmp_path,
        input_mode="descriptors",
        analysis_modes=["flat", "sensor", "descriptor_sensor"],
    )
    config["models"]["logreg_l2"] = {
        "estimator": "LogisticRegression",
        "analysis_modes": ["flat", "sensor", "descriptor_sensor"],
        "params": {"max_iter": 200},
    }
    config["feature_selection"] = [
        {"name": "baseline", "method": "none"},
        {
            "name": "sfs",
            "method": "sfs",
            "direction": "forward",
            "tol": 0.0,
            "analysis_modes": ["sensor"],
            "models": ["logreg"],
        },
        {
            "name": "sfsepoch",
            "method": "sfs",
            "direction": "forward",
            "tol": 0.0,
            "representations": ["epoch"],
        },
    ]
    config["representation"] = "recording"
    config["chance_method"] = "permutation"
    config["permutation_modes"] = ["flat"]
    output = decoding.run(config)
    saved_sweep = read_sweep(output)
    assert {"flat", "sensor", "descriptor_sensor"}.issubset(
        set(saved_sweep.results["analysis_mode"])
    )
    fits = set(saved_sweep.results["fit"].dropna().astype(str))

    def fit_id(unit):
        return f"artifacts/fits/fit_EO_baseline_adhd_{unit}"

    def null_method(unit):
        assessment = saved_sweep.result(fit_id(unit)).get_statistical_assessment()
        return set(pd.DataFrame(assessment)["NullMethod"])

    # only flat units without feature selection are permuted
    assert "binomial" not in null_method("flat_all_none_all_dimensions_baseline")
    assert null_method("sensor_Fz_none_all_dimensions_baseline") == {"binomial"}
    assert null_method("sensor_Fz_none_all_dimensions_sfs") == {"binomial"}
    sfs_result = saved_sweep.result(fit_id("sensor_Fz_none_all_dimensions_sfs"))
    assert not sfs_result.get_selected_features().empty
    # the SFS entry runs with the model it names only
    assert set(sfs_result.raw) == {"logreg"}
    baseline_result = saved_sweep.result(fit_id("sensor_Fz_none_all_dimensions_baseline"))
    assert set(baseline_result.raw) == {"logreg", "logreg_l2"}
    assert any("descriptor_sensor" in fit and "baseline" in fit for fit in fits)
    assert not any("descriptor_sensor" in fit and "sfs" in fit for fit in fits)
    # a variant limited to another representation is not run
    assert not any("sfsepoch" in fit for fit in fits)


def test_classical_plan_rejects_reduced_dimensions(tmp_path):
    config = _compact_config(
        tmp_path,
        input_mode="reduced_dimensions",
        analysis_modes=["flat"],
    )
    with pytest.raises(ValueError, match="Invalid input_mode"):
        build_classical_plan(config)


def test_classical_plan_requires_explicit_feature_selection(tmp_path):
    config = _compact_config(
        tmp_path,
        input_mode="descriptors",
        analysis_modes=["flat"],
    )
    config.pop("feature_selection")
    with pytest.raises(ValueError, match="feature_selection"):
        build_classical_plan(config)


def test_foundation_targets_keep_only_the_named_evals():
    from eeg_adhd_epilepsy.analysis import foundation_decoding as fdn

    evals = [{"name": "adhd", "target_col": "a"}, {"name": "sex", "target_col": "s"}]
    assert fdn._selected_evals({"evals": evals}) == evals
    assert fdn._selected_evals({"evals": evals, "targets": ["sex"]}) == [evals[1]]
    with pytest.raises(ValueError, match="age"):
        fdn._selected_evals({"evals": evals, "targets": ["age"]})
    # the positive controls left out; targets (--targets) still decide when given
    assert fdn._selected_evals({"evals": evals, "exclude_targets": ["sex"]}) == [evals[0]]
    both = {"evals": evals, "exclude_targets": ["sex"], "targets": ["adhd", "sex"]}
    assert fdn._selected_evals(both) == evals
    with pytest.raises(ValueError, match="pass --targets"):
        fdn._selected_evals({"evals": evals[1:], "exclude_targets": ["sex"]})


def test_foundation_model_entry_runs_under_its_name_and_modes(tmp_path, monkeypatch):
    """A model entry runs under its name and modes; seeds and a grid set each fit."""
    import coco_pipe.decoding.foundation_models as fm

    from eeg_adhd_epilepsy.analysis import foundation_decoding as fdn

    container = SimpleNamespace(meta={"sfreq": 200.0}, coords={"channel": ["Fz", "Cz"]})
    monkeypatch.setattr(fm, "normalize_inclusive_endpoint", lambda c, **_: (c, None))
    monkeypatch.setattr(
        fm,
        "check_capability",
        lambda key, **kwargs: SimpleNamespace(
            status="unavailable", reason=f"{key} {kwargs['backend_kwargs']}", to_dict=dict
        ),
    )
    scope = (None, pd.Series([0, 1]), np.array([0, 1]), None, 2)
    monkeypatch.setattr(fdn, "prepare_decoding_scope", lambda *args, **kwargs: scope)
    model_cfg = {
        "model_key": "reve",
        "name": "reve_scratch",
        "train_modes": ["full"],
        "segment_duration": 10.0,
        "window_mismatch_policy": "raise",
        "backend": "auto",
        "backend_kwargs": {"pretrained": False, "seed": 0},
    }
    records = list(
        fdn._enumerate_foundation_scope(
            condition="EO_baseline",
            model_cfg=model_cfg,
            container=container,
            spec=None,
            provenance={},
            evals=[{"name": "adhd", "target_col": "a", "group_col": "g"}],
            train_modes=["linear_probe", "full", "lora"],
            config={
                "session_col": "session",
                "subject_col": "subject",
                "cv": {"n_splits": 2},
                "random_state": 0,
                "on_unsupported": "skip",
            },
            derivative_root=tmp_path,
        )
    )
    assert [(r["model_key"], r["train_mode"]) for r in records] == [("reve_scratch", "full")]
    assert records[0]["reason"] == "reve {'pretrained': False, 'seed': 0}"
    assert "foundation_reve_scratch_full" in records[0]["output_dir"]

    # seeds: one fit each on the same split; a mode's grid is searched on inner folds
    monkeypatch.setattr(
        fm,
        "check_capability",
        lambda key, **kwargs: SimpleNamespace(status="available", to_dict=dict),
    )
    container = SimpleNamespace(X=np.zeros((2, 2, 2000)), **vars(container))
    metadata = pd.DataFrame({"sample_id": ["a", "b"]})
    scope = (container, pd.Series([0, 1]), np.array([0, 1]), metadata, 2)
    model_cfg |= {"grid": {"full": {"trainer__lr": [1e-4, 1e-3]}}, "trainer": {"full": {}}}
    units = list(
        fdn._enumerate_foundation_scope(
            condition="EO_baseline",
            model_cfg=model_cfg,
            container=container,
            spec=None,
            provenance={},
            evals=[{"name": "adhd", "target_col": "a", "group_col": "g"}],
            train_modes=["full"],
            config={
                "session_col": "session",
                "subject_col": "subject",
                "cv": {"n_splits": 2},
                "random_state": 0,
                "seeds": [1, 2],
                "training_defaults": {"full": {}},
                "device": "cpu",
                "class_weight": "balanced",
                "chance_method": "binomial",
                "n_permutations": 1,
                "store_null_distribution": False,
                "metrics": ["balanced_accuracy"],
                "verbose": False,
                "overwrite": False,
                "on_unsupported": "skip",
            },
            derivative_root=tmp_path,
        )
    )
    configs = [unit.experiment_config for unit in units]
    assert [c.random_state for c in configs] == [0, 0]
    assert {c.cv.random_state for c in configs} == {0}
    assert [c.models["reve_scratch_full"].backend_kwargs["seed"] for c in configs] == [1, 2]
    assert configs[0].grids == {"reve_scratch_full": {"trainer__lr": [1e-4, 1e-3]}}
    assert configs[0].tuning.enabled and configs[0].tuning.cv.group_key == "group_id"
    assert str(units[1].output_dir).endswith("foundation_reve_scratch_full_seed2")


def test_foundation_pooled_only_runs_only_the_pooled_scope(tmp_path, monkeypatch):
    """pooled_only loads every condition but builds units for the pooled scope alone."""
    from eeg_adhd_epilepsy.analysis import foundation_decoding as fdn

    monkeypatch.setattr(fdn, "build_loader_args", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(fdn, "get_foundation_model_spec", lambda key: None)
    monkeypatch.setattr(fdn, "foundation_provenance", lambda *a, **k: {})
    monkeypatch.setattr(fdn, "build_dataset", lambda args, meta, cond, **k: cond)
    monkeypatch.setattr(fdn, "container_outline", lambda container: container)
    monkeypatch.setattr(
        fdn, "pool_containers_streaming", lambda outlines, loaders: "+".join(outlines)
    )
    monkeypatch.setattr(
        fdn, "_foundation_scope_units", lambda cond, model, data, *a, **k: [(cond, data)]
    )
    config = {
        "conditions": ["EO", "EC"],
        "models": [
            {"model_key": "reve", "segment_duration": 10, "overlap": 0, "use_derivatives": False}
        ],
        "train_modes": ["full"],
        "evals": [{"name": "adhd"}],
    }

    def scopes(cfg):
        return list(fdn._iter_foundation_unit_batches(cfg, None, "h", tmp_path, []))

    eo, ec, pooled = [("EO", "EO")], [("EC", "EC")], [("pooled", "EO+EC")]
    assert scopes(config) == [eo, ec]
    assert scopes({**config, "run_pooled": True}) == [eo, ec, pooled]
    assert scopes({**config, "pooled_only": True}) == [pooled]


def test_foundation_run_wires_sweep_and_capability_without_gpu(tmp_path, monkeypatch):
    """Drive foundation_decoding.run() through the skip path (no neural training).

    Verifies the foundation-specific plumbing around the shared sweep scaffold:
    scope build, capability_matrix.csv, the runs/ inventory, the report, and a
    --reports-only re-run — all without model checkpoints or a GPU.
    """
    from eeg_adhd_epilepsy.analysis import foundation_decoding as fdn

    bids_root = tmp_path / "BIDS"
    bids_root.mkdir(parents=True)
    config = {
        "bids_root": str(bids_root),
        "dataset_name": "synthetic_foundation",
        "conditions": ["EO_baseline"],
        "run_pooled": False,
        "models": [
            {
                "model_key": "labram",
                "segment_duration": 10.0,
                "overlap": 0.0,
                "use_derivatives": True,
                "window_mismatch_policy": "raise",
                "backend": "auto",
                "backend_kwargs": {},
                "lora": {},
                "trainer": {"full": {}, "lora": {}},
            }
        ],
        "train_modes": ["full"],
        "training_defaults": {"full": {}},
        "metrics": ["accuracy"],
        "cv": {"n_splits": 2},
        "chance_method": "binomial",
        "n_permutations": 5,
        "store_null_distribution": False,
        "session_col": "session",
        "subject_col": "subject",
        "device": "cpu",
        "precision": "fp32",
        "on_unsupported": "skip",
        "class_weight": None,
        "n_jobs": 1,
        "random_state": 42,
        "verbose": False,
        "overwrite": False,
        "report_asset_urls": {
            "plotly": "about:blank",
            "tailwind": "about:blank",
            "pako": "about:blank",
        },
    }

    # Bypass data loading + coco-pipe model spec; the streamed scope generator
    # yields no unit batches and records a single capability skip (as
    # on_unsupported=skip would produce for a real backend).
    skip = {
        "condition": "EO_baseline",
        "target": "adhd",
        "model_key": "labram",
        "train_mode": "full",
        "primary": True,
        "status": "skipped",
        "reason": "backend unavailable in test",
        "capability": {
            "condition": "EO_baseline",
            "target": "adhd",
            "model_key": "labram",
            "train_mode": "full",
            "status": "unavailable",
            "reason": "backend unavailable in test",
        },
    }
    monkeypatch.setattr(
        fdn,
        "_iter_foundation_unit_batches",
        lambda config, metadata, cfg_hash, derivative_root, failures: (
            failures.append(skip) or iter(())
        ),
    )
    shared_comparison_calls = []
    monkeypatch.setattr(
        fdn,
        "generate_head_to_head_report",
        lambda **kwargs: shared_comparison_calls.append(kwargs),
    )
    config["write_shared_comparison_report"] = False

    output = fdn.run(config)
    assert (output / "runs" / "sweep_runs.json").exists()
    summary = json.loads((output / "runs" / "run_summary.json").read_text())
    assert summary["status"] == "FAILED"  # only a skip, no successful units
    capability = pd.read_csv(output / "capability_matrix.csv")
    assert (capability["status"] == "unavailable").any()
    assert list(
        (tmp_path / "reports" / "summary" / "decoding" / "synthetic_foundation").glob(
            "foundation_cfg-*/dataset_summary.html"
        )
    )
    assert shared_comparison_calls == []

    # --reports-only re-run reads the persisted inventory and regenerates reports.
    summary_html = next(
        (tmp_path / "reports" / "summary" / "decoding" / "synthetic_foundation").glob(
            "foundation_cfg-*/dataset_summary.html"
        )
    )
    summary_html.unlink()
    fdn.run({**config, "reports_only": True})
    assert summary_html.exists()


def _register_dummy_foundation_backend(name):
    from coco_pipe.decoding.foundation_models import register_backend
    from coco_pipe.decoding.foundation_models._base import BackendBase, check_weights

    class _DummyBackend(BackendBase):
        def __init__(self, metadata, n_outputs, device, train_mode, seed):
            self._metadata = metadata
            self._n_outputs = n_outputs
            self._device = device
            self._train_mode = train_mode
            self._seed = seed
            self.signal_metadata_ = None

        @classmethod
        def is_available(cls) -> bool:
            return True

        @classmethod
        def load(
            cls,
            model_key,
            metadata,
            n_outputs,
            device,
            train_mode,
            pretrained=True,
            seed=None,
            **kw,
        ):
            check_weights(pretrained, seed)
            return cls(metadata, n_outputs, device, train_mode, seed)

        def fit(self, X, y=None, **fit_params):
            return self

        def predict_proba(self, X):
            offset = 0.0 if self._seed is None else 0.15 * int(self._seed)
            p1 = np.clip(0.35 + offset + 0.1 * np.tanh(X[:, 0, 0]), 0.05, 0.95)
            return np.column_stack([1.0 - p1, p1]).astype(np.float32)

        def predict(self, X):
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

        def transform(self, X, *, return_tokens=False):
            return np.zeros((len(X), 2), dtype=np.float32)

        def reset_head(self, n_outputs: int):
            self._n_outputs = n_outputs
            return self

        def get_embedding_info(self):
            return self._metadata

    register_backend(name, _DummyBackend, overwrite=True)


def _raw_epoch_container(sfreq: float, segment_duration: float = 1.0):
    rng = np.random.default_rng(19)
    n_groups = 12
    epochs_per_group = 3
    groups = np.repeat([f"p{idx:02d}" for idx in range(n_groups)], epochs_per_group)
    labels = np.repeat(["Control"] * 6 + ["ADHD"] * 6, epochs_per_group)
    n_obs = len(groups)
    n_times = round(sfreq * segment_duration)
    X = rng.normal(scale=10.0, size=(n_obs, 2, n_times)).astype(np.float32)
    X[:, 0, 0] += (labels == "ADHD").astype(np.float32) * 5.0
    return DataContainer(
        X=X,
        dims=("obs", "channel", "time"),
        coords={
            "channel": np.asarray(["Fz", "Cz"], dtype=object),
            "time": np.arange(n_times) / sfreq,
            "combined_diagnosis": labels,
            "patient_group_id": groups,
            "subject": groups,
            "session": np.asarray(["01"] * n_obs, dtype=object),
            "condition": np.asarray(["EO_baseline"] * n_obs, dtype=object),
            "recording_id": groups,
        },
        ids=np.asarray([f"ep{idx:03d}" for idx in range(n_obs)], dtype=object),
        meta={"sfreq": sfreq},
    )


def _foundation_run_config(
    tmp_path,
    *,
    dataset_name,
    model_key,
    backend,
    train_modes,
    backend_kwargs=None,
    seeds=None,
):
    bids_root = tmp_path / "BIDS"
    bids_root.mkdir(exist_ok=True)
    config = {
        "bids_root": str(bids_root),
        "dataset_name": dataset_name,
        "conditions": ["EO_baseline"],
        "run_pooled": False,
        "models": [
            {
                "model_key": model_key,
                "segment_duration": 1.0,
                "overlap": 0.0,
                "use_derivatives": True,
                "window_mismatch_policy": "raise",
                "backend": backend,
                "backend_kwargs": dict(backend_kwargs or {}),
                "lora": {},
                "trainer": {mode: {"max_epochs": 1, "batch_size": 8} for mode in train_modes},
            }
        ],
        "train_modes": list(train_modes),
        "training_defaults": {mode: {"validation_fraction": 0.2} for mode in train_modes},
        "evals": [
            {
                "name": "adhd",
                "target_col": "combined_diagnosis",
                "group_col": "patient_group_id",
                "label_map": {"Control": "0", "ADHD": "1"},
                "positive_class": "1",
            }
        ],
        "metrics": ["accuracy", "balanced_accuracy"],
        "cv": {"n_splits": 3},
        "chance_method": "binomial",
        "n_permutations": 1,
        "store_null_distribution": False,
        "session_col": "session",
        "subject_col": "subject",
        "device": "cpu",
        "on_unsupported": "error",
        "class_weight": None,
        "sample_weight": "group",
        "n_jobs": 1,
        "random_state": 42,
        "verbose": False,
        "overwrite": False,
        "write_shared_comparison_report": False,
        "report_asset_urls": {
            "plotly": "about:blank",
            "tailwind": "about:blank",
            "pako": "about:blank",
        },
    }
    if seeds is not None:
        config["seeds"] = list(seeds)
    return config


def test_foundation_random_weights_seeds_share_outer_cv_folds_and_end_success(
    tmp_path, monkeypatch
):
    from coco_pipe.decoding import get_foundation_model_spec
    from coco_pipe.decoding.foundation_models import unregister_backend

    from eeg_adhd_epilepsy.analysis import foundation_decoding as fdn

    backend_name = "test_dummy_cnn_seed"
    _register_dummy_foundation_backend(backend_name)
    try:
        spec = get_foundation_model_spec("ctnet")
        container = _raw_epoch_container(float(spec.pretrained_sfreq), segment_duration=1.0)
        monkeypatch.setattr(fdn, "build_dataset", lambda *args, **kwargs: container)

        config = _foundation_run_config(
            tmp_path,
            dataset_name="synthetic_cnn_seeds",
            model_key="ctnet",
            backend=backend_name,
            train_modes=["full"],
            backend_kwargs={"pretrained": False},
            seeds=[0, 1],
        )

        output = fdn.run(config)
        assert (output / "_SUCCESS").exists()
        assert not (output / "_PARTIAL").exists()
        summary = json.loads((output / "runs" / "run_summary.json").read_text())
        assert summary["status"] == "SUCCESS"

        sweep = read_sweep(output)
        assert set(sweep.results["seed"]) == {0, 1}
        assert set(sweep.results["cv_random_state"]) == {42}
        preds = sweep.predictions()
        seed_folds = {}
        seed_probas = {}
        for seed in (0, 1):
            fit_id = sweep.results.loc[sweep.results["seed"] == seed, "fit"].iloc[0]
            part = preds[preds["fit"] == fit_id].sort_values("SampleID")
            seed_folds[seed] = dict(zip(part["SampleID"], part["Fold"], strict=True))
            seed_probas[seed] = part["y_proba_1"].to_numpy()
        # Both seeds must be scored on the exact same outer CV folds with distinct predictions.
        assert seed_folds[0] == seed_folds[1]
        assert not np.allclose(seed_probas[0], seed_probas[1])
    finally:
        unregister_backend(backend_name)


@pytest.mark.parametrize("train_modes", [["full", "lora"], ["lora"]])
def test_foundation_finetuning_only_run_ends_success(tmp_path, monkeypatch, train_modes):
    from coco_pipe.decoding import get_foundation_model_spec
    from coco_pipe.decoding.foundation_models import unregister_backend

    from eeg_adhd_epilepsy.analysis import foundation_decoding as fdn

    backend_name = "test_dummy_finetune_success"
    _register_dummy_foundation_backend(backend_name)
    try:
        spec = get_foundation_model_spec("cbramod")
        container = _raw_epoch_container(float(spec.pretrained_sfreq), segment_duration=1.0)
        monkeypatch.setattr(fdn, "build_dataset", lambda *args, **kwargs: container)

        config = _foundation_run_config(
            tmp_path,
            dataset_name="synthetic_finetune_only",
            model_key="cbramod",
            backend=backend_name,
            train_modes=train_modes,
        )

        output = fdn.run(config)
        assert (output / "_SUCCESS").exists()
        assert not (output / "_PARTIAL").exists()
        summary = json.loads((output / "runs" / "run_summary.json").read_text())
        assert summary["status"] == "SUCCESS"
        results = read_sweep(output).results
        assert set(results["train_mode"]) == set(train_modes)
    finally:
        unregister_backend(backend_name)


def test_matched_descriptor_unit_balances_each_cell_after_qc(tmp_path, monkeypatch):
    """A matched descriptor unit matches per cell after its own QC and 3-window minimum."""
    from eeg_adhd_epilepsy.analysis.dataset import filter_cohort_container

    rng = np.random.default_rng(23)
    # Cell (M, 8): 4 Controls (c0 flagged all 4 windows, c1 flagged 2 -> <3) + 2 ADHD -> 2 vs 2.
    # Cell (F, 10): 3 Controls + 2 ADHD (a2 flagged all 4 windows) -> 1 vs 1.
    specs = [
        ("c0", "Control", 0, "M", 8.2),
        ("c1", "Control", 0, "M", 8.4),
        ("c2", "Control", 0, "M", 8.6),
        ("c3", "Control", 0, "M", 8.8),
        ("a0", "ADHD", 1, "M", 8.3),
        ("a1", "ADHD", 1, "M", 8.7),
        ("c4", "Control", 0, "F", 10.1),
        ("c5", "Control", 0, "F", 10.4),
        ("c6", "Control", 0, "F", 10.7),
        ("a2", "ADHD", 1, "F", 10.2),
        ("a3", "ADHD", 1, "F", 10.5),
    ]

    def build(args, metadata, condition, target_col=None):
        rows = [(s, d, a, sex, age, w) for s, d, a, sex, age in specs for w in range(4)]
        n = len(rows)
        ids = np.asarray([f"{s}_w{w}" for s, *_, w in rows], dtype=object)
        container = DataContainer(
            X=rng.normal(size=(n, 2)),
            dims=("obs", "feature"),
            coords={
                "feature": ["band_alpha_ch-Fz", "band_alpha_ch-Cz"],
                "feature_family": ["band", "band"],
                "feature_channel": ["Fz", "Cz"],
                "feature_measure": ["alpha", "alpha"],
                "feature_subfamily": ["alpha", "alpha"],
                "feature_descriptor": ["alpha", "alpha"],
                "combined_diagnosis": np.asarray([r[1] for r in rows], dtype=object),
                "adhd": np.asarray([r[2] for r in rows]),
                "sex": np.asarray([r[3] for r in rows], dtype=object),
                "age": np.asarray([r[4] for r in rows]),
                "patient_group_id": np.asarray([r[0] for r in rows], dtype=object),
                "subject": np.asarray([r[0] for r in rows], dtype=object),
                "recording_id": np.asarray([r[0] for r in rows], dtype=object),
                "session": np.asarray(["01"] * n, dtype=object),
                "condition": np.asarray([condition] * n, dtype=object),
            },
            ids=ids,
            meta={
                "family_qc_group_by": "measure",
                "family_qc_bad_ids": {
                    "alpha": [f"{condition}|c0_w{w}" for w in range(4)]
                    + [f"{condition}|c1_w{w}" for w in range(2)]
                    + [f"{condition}|a2_w{w}" for w in range(4)],
                },
            },
        )
        return filter_cohort_container(
            container,
            group_filters=args.group_filters,
            filter_col=[],
            filter_val=[],
            matched=bool(args.matched),
            covariates=args.match_covariates,
            min_windows_per_child=args.min_windows_per_child,
        )

    monkeypatch.setattr(decoding, "build_dataset", build)
    config = _compact_config(tmp_path, input_mode="descriptors", analysis_modes=["flat"]) | {
        "matched": True,
        "representation": "epoch",
        "min_windows_per_child": 3,
        "group_filters": [{"adhd": [0]}, {"adhd": [1]}],
        "qc": {"outlier": {"group_by": "measure", "unit_outlier_group_fraction": 0.2}},
        "write_shared_comparison_report": False,
    }
    preds = read_sweep(decoding.run(config)).predictions()
    sex_of = {s: sex for s, _, _, sex, _ in specs}
    age_of = {s: np.floor(age) for s, _, _, _, age in specs}
    kept = preds.drop_duplicates("Group_id").assign(
        sex=lambda d: d["Group_id"].map(sex_of),
        age=lambda d: d["Group_id"].map(age_of),
    )
    cells = kept.groupby(["sex", "age", "y_true"]).size().unstack("y_true")
    assert cells.to_dict("index") == {("F", 10.0): {0: 1, 1: 1}, ("M", 8.0): {0: 2, 1: 2}}
    assert {"c0", "c1", "a2"}.isdisjoint(set(kept["Group_id"]))
    assert preds.groupby("Group_id").size().ge(3).all()
    assert preds.groupby("match_pair")["Fold"].nunique().eq(1).all()


def test_matched_pooled_unit_uses_same_children_in_eo_and_ec(tmp_path, monkeypatch):
    """A matched pooled unit keeps the exact same children in EO and EC."""
    from eeg_adhd_epilepsy.analysis.dataset import filter_cohort_container

    rng = np.random.default_rng(31)
    # c0, c1 have EO only; c5, c6 have EC only; c2..c4 and a0..a2 have both EO and EC.
    eo_specs = [(f"c{i}", "Control", 0) for i in range(5)] + [
        (f"a{i}", "ADHD", 1) for i in range(3)
    ]
    ec_specs = [(f"c{i}", "Control", 0) for i in range(2, 7)] + [
        (f"a{i}", "ADHD", 1) for i in range(3)
    ]

    def build(args, metadata, condition, target_col=None):
        specs = eo_specs if condition == "EO_baseline" else ec_specs
        n = len(specs)
        container = DataContainer(
            X=rng.normal(size=(n, 4)),
            dims=("obs", "feature"),
            coords={
                "feature": [f"e{i}" for i in range(4)],
                "combined_diagnosis": np.asarray([d for _, d, _ in specs], dtype=object),
                "adhd": np.asarray([a for _, _, a in specs]),
                "sex": np.asarray(["F"] * n, dtype=object),
                "age": np.asarray([11.1] * n),
                "patient_group_id": np.asarray([s for s, _, _ in specs], dtype=object),
                "subject": np.asarray([s for s, _, _ in specs], dtype=object),
                "session": np.asarray(["01"] * n, dtype=object),
                "condition": np.asarray([condition] * n, dtype=object),
            },
            ids=np.asarray([f"{s}_{condition}" for s, _, _ in specs], dtype=object),
        )
        return filter_cohort_container(
            container,
            group_filters=args.group_filters,
            filter_col=[],
            filter_val=[],
            matched=bool(args.matched),
            covariates=args.match_covariates,
        )

    monkeypatch.setattr(decoding, "build_dataset", build)
    config = _compact_config(
        tmp_path, input_mode="foundation_embeddings", analysis_modes=["flat"]
    ) | {
        "embedding_model_key": "demo",
        "conditions": ["EO_baseline", "EC_baseline"],
        "run_pooled": True,
        "matched": True,
        "group_filters": [{"adhd": [0]}, {"adhd": [1]}],
        "write_shared_comparison_report": False,
    }
    sweep = read_sweep(decoding.run(config))
    pooled_fit = sweep.results.loc[sweep.results["scope"] == "pooled", "fit"].iloc[0]
    preds = sweep.predictions()
    preds = preds[preds["fit"] == pooled_fit]
    eo_children = set(preds.loc[preds["SampleID"].str.endswith("_EO_baseline"), "Group_id"])
    ec_children = set(preds.loc[preds["SampleID"].str.endswith("_EC_baseline"), "Group_id"])
    assert eo_children == ec_children
    assert {"c0", "c1", "c5", "c6"}.isdisjoint(eo_children)
    assert preds.drop_duplicates("Group_id")["y_true"].value_counts().to_dict() == {0: 3, 1: 3}
    assert preds.groupby("Group_id")["match_pair"].nunique().eq(1).all()
    assert preds.groupby("match_pair")["Fold"].nunique().eq(1).all()


def test_matched_descriptor_skips_unit_when_class_order_class_is_dropped(tmp_path, monkeypatch):
    groups, labels, coords = _observation_coords()
    ages = np.repeat([7.1, 7.4, 10.2, 15.1, 10.3, 10.7, 15.2, 15.6], 2)
    age_groups = np.repeat(["5-8", "5-8", "9-12", "13-18", "9-12", "9-12", "13-18", "13-18"], 2)
    container = DataContainer(
        X=np.random.default_rng(37).normal(size=(len(groups), 2)),
        dims=("obs", "feature"),
        coords={
            **coords,
            "feature": ["band_alpha_ch-Fz", "band_alpha_ch-Cz"],
            "adhd": (labels == "ADHD").astype(int),
            "sex": np.full(len(groups), "M", dtype=object),
            "age": ages,
            "age_group": age_groups,
        },
        ids=np.asarray([f"r{i:03d}" for i in range(len(groups))], dtype=object),
    )
    monkeypatch.setattr(decoding, "build_dataset", lambda *args, **kwargs: container)
    config = _compact_config(tmp_path, input_mode="descriptors", analysis_modes=["flat"]) | {
        "matched": True,
        "group_filters": [{"adhd": [0]}, {"adhd": [1]}],
        "evals": [
            {
                "name": "age_separation",
                "target_col": "age_group",
                "class_order": ["5-8", "9-12", "13-18"],
            }
        ],
        "write_shared_comparison_report": False,
    }
    output = decoding.run(config)
    assert read_sweep(output).results.empty
    skipped = json.loads((output / "runs" / "run_summary.json").read_text())["skipped"]
    assert len(skipped) == 1
    assert "age_separation" in skipped[0]["reason"] and "2 of 3 classes" in skipped[0]["reason"]


def test_matched_covariate_only_cv_is_near_chance_under_pair_grouping(tmp_path, monkeypatch):
    from sklearn.metrics import roc_auc_score

    from eeg_adhd_epilepsy.analysis.dataset import match_groups, metadata_container

    rows = [
        (f"c_{sex}_{age}_{ep}_{au}_{g}", "ADHD" if g else "Control", g, sex, float(age), ep, au)
        for sex in ("F", "M")
        for age in (6, 9, 12, 15, 18)
        for ep in (0, 1)
        for au in (0, 1)
        for g in (0, 1)
    ]
    n = len(rows)
    base = DataContainer(
        X=np.zeros((n, 1)),
        dims=("obs", "feature"),
        coords={
            "feature": ["dummy"],
            "combined_diagnosis": np.asarray([r[1] for r in rows], dtype=object),
            "adhd": np.asarray([r[2] for r in rows]),
            "sex": np.asarray([r[3] for r in rows], dtype=object),
            "age": np.asarray([r[4] for r in rows]),
            "epilepsy": np.asarray([r[5] for r in rows]),
            "autism": np.asarray([r[6] for r in rows]),
            "patient_group_id": np.asarray([r[0] for r in rows], dtype=object),
            "subject": np.asarray([r[0] for r in rows], dtype=object),
            "session": np.asarray(["01"] * n, dtype=object),
            "condition": np.asarray(["EO_baseline"] * n, dtype=object),
        },
        ids=np.asarray([r[0] for r in rows], dtype=object),
    )
    matched = match_groups(
        metadata_container(base, ["sex", "age", "epilepsy", "autism"]),
        [{"adhd": [0]}, {"adhd": [1]}],
        covariates=["epilepsy", "autism"],
        random_state=0,
    )
    monkeypatch.setattr(decoding, "build_dataset", lambda *args, **kwargs: matched)
    base_cfg = _compact_config(tmp_path, input_mode="metadata", analysis_modes=["flat"]) | {
        "matched": True,
        "group_filters": [{"adhd": [0]}, {"adhd": [1]}],
        "match_covariates": ["epilepsy", "autism"],
        "cv": {"n_splits": 5},
        "tuning": {"enabled": True, "scoring": "balanced_accuracy", "n_splits": 3},
        "metrics": ["accuracy", "roc_auc"],
        "write_shared_comparison_report": False,
    }
    base_cfg["models"]["logreg"]["grid"] = {"C": [0.1, 1.0]}

    aucs = []
    for seed in range(6):
        preds = read_sweep(decoding.run({**base_cfg, "random_state": seed})).predictions()
        assert preds.groupby("match_pair")["Fold"].nunique().eq(1).all()
        aucs.append(roc_auc_score(preds["y_true"], preds["y_proba_1"]))
    assert abs(float(np.mean(aucs)) - 0.5) < 0.06


def test_pooled_drops_two_label_children_leaving_per_condition_untouched(tmp_path, monkeypatch):
    rng = np.random.default_rng(19)
    children = [f"p{i:02d}" for i in range(6)]

    def build(args, metadata, condition, target_col=None):
        labels = ["Control", "Control", "Control", "ADHD", "ADHD", "ADHD"]
        if condition == "EC_baseline":
            labels[0] = "ADHD"
        return DataContainer(
            X=rng.normal(size=(len(children), 3)),
            dims=("obs", "feature"),
            coords={
                "feature": ["f0", "f1", "f2"],
                "combined_diagnosis": np.asarray(labels, dtype=object),
                "patient_group_id": np.asarray(children, dtype=object),
                "subject": np.asarray([f"{c}_{condition}" for c in children], dtype=object),
                "session": np.asarray(["01"] * len(children), dtype=object),
                "condition": np.asarray([condition] * len(children), dtype=object),
            },
            ids=np.asarray([f"{c}_{condition}" for c in children], dtype=object),
        )

    monkeypatch.setattr(decoding, "build_dataset", build)
    config = _compact_config(tmp_path, input_mode="descriptors", analysis_modes=["flat"])
    config |= {
        "conditions": ["EO_baseline", "EC_baseline"],
        "run_pooled": True,
        "write_shared_comparison_report": False,
        "evals": [
            *config["evals"],
            {
                "name": "condition_separation",
                "target_col": "condition",
                "positive_class": "EC_baseline",
            },
        ],
    }
    output = decoding.run(config)
    sweep = read_sweep(output)
    preds, fits = sweep.predictions(), sweep.results.set_index(["scope", "target"])["fit"]

    def groups_for(scope, target):
        return set(preds.loc[preds["fit"] == fits[(scope, target)], "Group"])

    assert groups_for("EO_baseline", "adhd") == set(children)
    assert groups_for("EC_baseline", "adhd") == set(children)
    assert groups_for("pooled", "adhd") == set(children) - {"p00"}
    assert groups_for("pooled", "condition_separation") == set(children)
    summary = json.loads((output / "runs" / "run_summary.json").read_text())
    assert summary["pooled_two_label_children_dropped"] == {"adhd": 1}


def test_classical_primary_flag_excludes_feature_selection_fits(tmp_path, monkeypatch):
    groups, labels, coords = _observation_coords()
    container = DataContainer(
        X=np.random.default_rng(17).normal(size=(len(groups), 4)),
        dims=("obs", "feature"),
        coords={**coords, "feature": [f"band_alpha_ch-C{i}" for i in range(4)]},
        ids=np.asarray([f"r{i:03d}" for i in range(len(groups))]),
    )
    monkeypatch.setattr(decoding, "build_dataset", lambda *args, **kwargs: container)
    config = _compact_config(tmp_path, input_mode="descriptors", analysis_modes=["flat"]) | {
        "feature_selection": [
            {"name": "baseline", "method": "none"},
            {"name": "sfs", "method": "sfs", "n_features": 2, "direction": "forward"},
        ],
        "write_shared_comparison_report": False,
    }
    results = read_sweep(decoding.run(config)).results
    assert dict(zip(results["selection_mode"], results["primary"], strict=True)) == {
        "baseline": True,
        "sfs": False,
    }


def test_foundation_matched_groups_outer_and_validation_splits_by_match_pair(tmp_path, monkeypatch):
    import torch.nn as nn
    from coco_pipe.decoding import get_foundation_model_spec
    from coco_pipe.decoding.foundation_models import register_backend, unregister_backend
    from coco_pipe.decoding.foundation_models._base import BackendBase

    from eeg_adhd_epilepsy.analysis import foundation_decoding as fdn
    from eeg_adhd_epilepsy.analysis.dataset import filter_cohort_container
    from eeg_adhd_epilepsy.analysis.utils.decoding import resolve_decoding_paths

    splits: list[tuple[set[str], set[str]]] = []

    class _Linear(nn.Module):
        def __init__(self, backend, output_dim: int):
            super().__init__()
            self.head = nn.Linear(2, output_dim)

        def forward(self, X, sample_weight=None):
            return self.head(X.mean(dim=-1))

    class _SkorchDummy(BackendBase):
        def __init__(self, metadata, n_outputs, device, train_mode):
            self._metadata, self._n_outputs = metadata, n_outputs
            self._device, self._train_mode = device, train_mode

        @classmethod
        def is_available(cls) -> bool:
            return True

        @classmethod
        def load(cls, model_key, metadata, n_outputs, device, train_mode, **kw):
            return cls(metadata, n_outputs, device, train_mode)

        def _get_skorch_module(self):
            return _Linear

        def fit(self, X, y=None, **fit_params):
            super().fit(X, y, **fit_params)
            splits.append((set(self._training_groups_), set(self._validation_groups_)))
            return self

        def predict(self, X):
            return self.predict_proba(X).argmax(axis=1)

        def transform(self, X, *, return_tokens=False):
            return X.mean(axis=-1)

        def reset_head(self, n_outputs: int):
            self._n_outputs = n_outputs
            return self

        def get_embedding_info(self):
            return self._metadata

    backend_name = "test_dummy_skorch_match_pair"
    register_backend(backend_name, _SkorchDummy, overwrite=True)
    try:
        sfreq = float(get_foundation_model_spec("cbramod").pretrained_sfreq)
        n_times, rng = round(sfreq), np.random.default_rng(41)
        # 2 cells: (M, 8) and (F, 10), each 5 Ctrl + 4 ADHD -> 8 matched pairs (16 children).
        specs = (
            [(f"c{i}", "Control", 0, "M", 8.2) for i in range(5)]
            + [(f"a{i}", "ADHD", 1, "M", 8.4) for i in range(4)]
            + [(f"c{i}", "Control", 0, "F", 10.1) for i in range(5, 10)]
            + [(f"a{i}", "ADHD", 1, "F", 10.3) for i in range(4, 8)]
        )

        def build(args, metadata, condition, target_col=None):
            rows = [(s, d, a, sex, age, w) for s, d, a, sex, age in specs for w in range(3)]
            n = len(rows)
            dc = DataContainer(
                X=rng.normal(scale=10.0, size=(n, 2, n_times)).astype(np.float32),
                dims=("obs", "channel", "time"),
                coords={
                    "channel": np.asarray(["Fz", "Cz"], dtype=object),
                    "time": np.arange(n_times) / sfreq,
                    "combined_diagnosis": np.asarray([r[1] for r in rows], dtype=object),
                    "adhd": np.asarray([r[2] for r in rows]),
                    "sex": np.asarray([r[3] for r in rows], dtype=object),
                    "age": np.asarray([r[4] for r in rows]),
                    "patient_group_id": np.asarray([r[0] for r in rows], dtype=object),
                    "subject": np.asarray([r[0] for r in rows], dtype=object),
                    "session": np.asarray(["01"] * n, dtype=object),
                    "condition": np.asarray([condition] * n, dtype=object),
                    "recording_id": np.asarray([r[0] for r in rows], dtype=object),
                },
                ids=np.asarray([f"{r[0]}_{condition}_w{r[5]}" for r in rows], dtype=object),
                meta={"sfreq": sfreq},
            )
            return filter_cohort_container(
                dc,
                group_filters=args.group_filters,
                filter_col=[],
                filter_val=[],
                matched=bool(args.matched),
                covariates=args.match_covariates,
                min_windows_per_child=args.min_windows_per_child,
            )

        monkeypatch.setattr(fdn, "build_dataset", build)
        base_cfg = _foundation_run_config(
            tmp_path,
            dataset_name="synth_matched",
            model_key="cbramod",
            backend=backend_name,
            train_modes=["full"],
        )
        base_cfg["training_defaults"]["full"] = {
            "validation_fraction": 0.25,
            "early_stopping_patience": 2,
        }
        matched_out = fdn.run(
            {
                **base_cfg,
                "conditions": ["EO_baseline", "EC_baseline"],
                "run_pooled": True,
                "matched": True,
                "group_filters": [{"adhd": [0]}, {"adhd": [1]}],
            }
        )
        sweep = read_sweep(matched_out)
        preds = sweep.predictions()
        assert len(splits) == 9  # 3 scopes (EO, EC, pooled) x 3 outer folds
        for idx, (_, row) in enumerate(sweep.results.iterrows()):
            part = preds[preds["fit"] == row["fit"]]
            assert part["Group_id"].nunique() == 16 and part["match_pair"].nunique() == 8
            assert part.groupby("match_pair")["Fold"].nunique().eq(1).all()
            assert part.groupby("match_pair")["y_true"].nunique().eq(2).all()
            all_pairs = set(part["match_pair"])
            for fold, (train_g, val_g) in enumerate(splits[3 * idx : 3 * (idx + 1)]):
                test_pairs = set(part.loc[part["Fold"] == fold, "match_pair"])
                assert train_g and val_g and train_g.isdisjoint(val_g)
                assert train_g | val_g == all_pairs - test_pairs

        # Unmatched cohort keeps child-level outer + validation splits and identical run folder.
        splits.clear()
        unmatched_cfg = {**base_cfg, "dataset_name": "synth_unmatched"}
        expected_dir = resolve_decoding_paths(unmatched_cfg, input_mode="foundation")[1]
        unmatched_out = fdn.run(unmatched_cfg)
        assert unmatched_out == expected_dir
        u_preds = read_sweep(unmatched_out).predictions()
        assert "match_pair" not in u_preds.columns
        all_children = {s for s, *_ in specs}
        assert set(u_preds["Group"]) == all_children
        assert u_preds.groupby("Group")["Fold"].nunique().eq(1).all()
        assert len(splits) == 3
        for fold, (train_g, val_g) in enumerate(splits):
            test_children = set(u_preds.loc[u_preds["Fold"] == fold, "Group"])
            assert train_g and val_g and train_g.isdisjoint(val_g)
            assert train_g | val_g == all_children - test_children
    finally:
        unregister_backend(backend_name)
