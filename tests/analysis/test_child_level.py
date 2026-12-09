import json

import numpy as np
import pandas as pd
import pytest
from coco_pipe.decoding import read_sweep

from eeg_adhd_epilepsy.analysis import child_level
from eeg_adhd_epilepsy.analysis.dataset import condition_blocks
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

CONDITIONS = ["EO_baseline", "EC_baseline"]


def _windows(n_children=40, n_windows=12, d=8, seed=0):
    """Children whose label shifts the first feature of their EC windows only."""
    rng = np.random.default_rng(seed)
    y = pd.Series(np.arange(n_children) % 2, index=[f"c{i:02d}" for i in range(n_children)])
    X, child, condition = [], [], []
    for name, label in y.items():
        for cond in CONDITIONS:
            x = rng.normal(size=(n_windows, d))
            if cond == CONDITIONS[1]:
                x[:, 0] += 1.5 * label
            X.append(x)
            child += [name] * n_windows
            condition += [cond] * n_windows
    return np.vstack(X).astype(np.float32), np.array(child), np.array(condition), y


def test_condition_blocks_are_condition_means_and_their_difference():
    X = np.array([[1.0], [3.0], [10.0], [0.0]])
    blocks = condition_blocks(
        X, ["a", "a", "a", "b"], [*CONDITIONS[:1] * 2, *CONDITIONS[1:] * 2], CONDITIONS
    )
    assert list(blocks) == ["EO", "EC", "EC-EO"]
    assert list(blocks["EO"].index) == ["a"]  # b has no EO window
    assert blocks["EO"].iloc[0, 0] == 2.0 and blocks["EC-EO"].iloc[0, 0] == 8.0


@pytest.fixture
def child_run(tmp_path, monkeypatch):
    """The child-level run on synthetic children: c00-c04 have no EC window, only c00-c29
    have descriptors."""
    X, child, condition, y = _windows()
    keep = ~(np.isin(child, y.index[:5]) & (condition == CONDITIONS[1]))
    X, child, condition = X[keep], child[keep], condition[keep]
    has_desc = np.isin(child, y.index[:30])
    sources = {
        "m": condition_blocks(X, child, condition, CONDITIONS),
        "desc-summary": condition_blocks(
            X[has_desc, :3], child[has_desc], condition[has_desc], CONDITIONS
        ),
    }
    monkeypatch.setattr(
        child_level,
        "load_inputs",
        lambda config, plan: (y, {"m": (X, child, condition)}, sources, [], None),
    )
    config = load_yaml_config("configs/analyses/decoding/child_level.yaml")
    config |= {
        "dataset_name": "synthetic",
        "conditions": CONDITIONS,
        "bids_root": str(tmp_path),
        "derivative_root": str(tmp_path / "decoding"),
        "evals": [{"name": "med_adhd_vs_ctrl", "target_col": "diagnosis"}],
        "n_permutations": 9,
        "n_jobs": 2,
    }
    config["attention"] |= {"n_restarts": 1}
    return config


def test_run_scores_each_method_on_every_child_with_its_inputs(child_run):
    root = child_level.run(child_run)
    summary = json.loads((root / "summary.json").read_text())
    n = {name: r["n_children"] for name, r in summary.items()}
    assert n["mean|EO|m"] == 40 and n["mean|EC|m"] == 35 and n["mean|EO+EC|m"] == 35
    assert n["mean|EO|desc-summary"] == 30 and n["early|EO|m+desc-summary"] == 30
    assert n["late|EO|m+desc-summary"] == 40  # each child's available scores
    assert n["attention|EO+EC|m"] == 40 and n["late|headline|every-input"] == 40
    assert n["stack|EO+EC+diff|embeddings"] == 40 and n["stack|EO+EC+diff|every-input"] == 40
    # the signal is in EC, for the linear and the attention models
    assert summary["mean|EC|m"]["auc"] > 0.9 > summary["mean|EO|m"]["auc"]
    assert summary["attention|EC|m"]["auc"] > 0.8
    # one weight per test window, summing to one per child
    weights = pd.read_csv(root / "attention_m.csv")
    assert np.allclose(weights.groupby("child")["attention"].sum(), 1.0, atol=1e-5)

    # every model is a decoding unit, resumed on a rerun with the same scores
    sweep = read_sweep(root).results
    assert len(sweep) == 18 and (sweep["status"] == "success").all()
    scores = pd.read_csv(root / "scores.csv", index_col="child")
    assert child_level.run(child_run) == root
    resumed = read_sweep(root).results
    assert (resumed["reason"] == "resumed").all()
    pd.testing.assert_frame_equal(pd.read_csv(root / "scores.csv", index_col="child"), scores)


def test_a_failed_model_is_left_out_and_the_run_finishes(child_run, monkeypatch):
    labels, windows, sources, _, _ = child_level.load_inputs(child_run, None)
    # a source whose features hold NaN: its logistic regressions fail inside the fit
    bad = {c: frame.assign(nan=np.nan) for c, frame in sources["m"].items()}
    monkeypatch.setattr(
        child_level,
        "load_inputs",
        lambda config, plan: (labels, windows, sources | {"bad": bad}, [], None),
    )
    child_run["attention"] |= {"max_epochs": 5}
    root = child_level.run(child_run)
    summary = json.loads((root / "summary.json").read_text())
    left_out = json.loads((root / "left_out.json").read_text())
    assert "mean|EO|bad" in left_out and "mean|EO|bad" not in summary
    assert "late|headline|every-input" in left_out  # the headline needs every input
    assert "stack|EO+EC+diff|embeddings" in left_out  # so does stacking
    assert "mean|EO|m" in summary and "attention|EO+EC|m" in summary
    # a rerun that fails leaves old rows in the tables: the sweep record says not to use them
    runs_path = root / "runs" / "sweep_runs.json"
    records = json.loads(runs_path.read_text())
    fit = next(record["fit"] for record in records if record.get("unit_name") == "mean|EO|m")
    for record in records:
        if record.get("fit") == fit:
            record |= {"status": "failed", "reason": "MemoryError"}
    runs_path.write_text(json.dumps(records))
    sweep = read_sweep(root)
    assert child_level.unit_scores(sweep, fit) == (None, "MemoryError")
    out_dir = next(r["output_dir"] for r in records if r.get("unit_name") == "mean|EO|m")
    assert child_level._fit_id(sweep, out_dir) == fit


def test_a_score_of_one_class_is_left_out_of_the_summary():
    labels = pd.Series([0, 1, 0, 1], index=["a", "b", "c", "d"])
    scores = {
        "both": pd.Series([0.1, 0.9, 0.2, 0.8], index=labels.index),
        "controls": pd.Series([0.3, 0.4], index=["a", "c"]),  # one class only
    }
    left_out = {}
    _, summary = child_level.score_table(scores, labels, 9, left_out)
    assert list(summary) == ["both"] and list(left_out) == ["controls"]


def test_load_inputs_reads_each_scope_through_the_shared_loader(monkeypatch, tmp_path):
    from coco_pipe.io import DataContainer

    from eeg_adhd_epilepsy.analysis import dataset
    from eeg_adhd_epilepsy.analysis.utils.decoding import build_child_level_plan

    children = [f"p{i}" for i in range(6)]
    diagnosis = ["Control", "ADHD"] * 3

    def build(args, metadata, condition, target_col=None):
        windows = 1 if args.input_mode == "descriptors" else 3
        child = np.repeat(children, windows)
        coords = {
            "combined_diagnosis": np.repeat(diagnosis, windows),
            "adhd": np.repeat([0, 1] * 3, windows),
            "sex": np.asarray(["M"] * len(child), dtype=object),
            "age": np.asarray([9.2] * len(child)),
            "patient_group_id": child,
            "subject": child,
            "session": ["01"] * len(child),
            "condition": [condition] * len(child),
        }
        ids = np.array([f"{c}_{k}" for c, k in zip(child, range(len(child)))])
        if args.input_mode == "foundation_embeddings":
            X = np.arange(len(child) * 4, dtype=float).reshape(-1, 4)
            return DataContainer(X=X, dims=("obs", "feature"), coords=coords, ids=ids)
        # two measures over two sensors; p1 is flagged in one of the two measures in EC
        container = DataContainer(
            X=np.ones((len(child), 4)) * np.arange(4),
            dims=("obs", "feature"),
            coords={
                **coords,
                "feature": np.array(["a_s1", "a_s2", "b_s1", "b_s2"], dtype=object),
                "feature_measure": np.array(["a", "a", "b", "b"], dtype=object),
            },
            ids=ids,
        )
        container.meta = {
            "family_qc_bad_ids": {"a": [f"EC_baseline|{ids[1]}"]} if "EC" in condition else {},
            "family_qc_group_by": "measure",
        }
        return container

    monkeypatch.setattr(dataset, "build_dataset", build)
    config = load_yaml_config("configs/analyses/decoding/child_level.yaml") | {
        "dataset_name": "synthetic",
        "conditions": CONDITIONS,
        "bids_root": str(tmp_path),
        "embedding_models": ["m"],
        "descriptor_table_path": "table.parquet",
        "evals": [
            {
                "name": "ldx_vs_mph",
                "target_col": "combined_diagnosis",
                "group_col": "patient_group_id",
                "label_map": {"Control": "0", "ADHD": "1"},
                "positive_class": "1",
            },
            {"name": "sex_separation", "target_col": "sex", "positive_class": "M"},
        ],
    }
    plan = build_child_level_plan(config)
    assert plan.target["name"] == "ldx_vs_mph"
    labels, windows, sources, _, pair_ids = child_level.load_inputs(config, plan)
    assert pair_ids is None
    assert labels.to_dict() == {c: i % 2 for i, c in enumerate(children)}
    X, child, condition = windows["m"]
    assert X.shape == (36, 4) and set(condition) == set(CONDITIONS)  # 3 windows x 6 x 2
    assert list(sources) == ["m", "desc-summary", "desc-pca"]
    # the summary: each measure (a, b) averaged over its sensors
    assert sources["desc-summary"]["EO"].iloc[0].tolist() == [0.5, 2.5]
    # the unit QC drops p1's EC descriptors (flagged in 1 of 2 measures > 0.2)
    assert "p1" in sources["desc-pca"]["EO"].index and "p1" not in sources["desc-pca"]["EC"].index

    # matched=True extracts per-child pair_ids aligned to labels, one control + one ADHD per pair
    matched_cfg = config | {"matched": True, "group_filters": [{"adhd": [0]}, {"adhd": [1]}]}
    m_labels, _, _, _, m_pair_ids = child_level.load_inputs(matched_cfg, plan)
    assert m_pair_ids is not None and list(m_pair_ids.index) == list(m_labels.index)
    assert m_labels.groupby(m_pair_ids).apply(set).eq({0, 1}).all()


def test_child_folds_keeps_matched_pairs_together():
    from eeg_adhd_epilepsy.analysis.utils.decoding import build_child_level_plan

    config = load_yaml_config("configs/analyses/decoding/child_level.yaml") | {
        "conditions": CONDITIONS,
        "embedding_models": ["m"],
        "evals": [{"name": "adhd", "target_col": "diagnosis"}],
        "cv": {"n_splits": 5},
    }
    plan = build_child_level_plan(config)
    labels = pd.Series([0, 1] * 10, index=[f"c{i:02d}" for i in range(20)])
    pair_ids = pd.Series([f"pair_{i // 2:02d}" for i in range(20)], index=labels.index)

    fold = child_level.child_folds(labels, plan, pair_ids=pair_ids)
    assert fold.groupby(pair_ids).nunique().eq(1).all()
    assert fold.nunique() == 5
