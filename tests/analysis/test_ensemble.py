import numpy as np
import pandas as pd
import pytest
from coco_pipe.decoding import (
    ClassicalModelConfig,
    CVConfig,
    DecodingUnit,
    ExperimentConfig,
    execute_decoding_sweep,
    unit_predictions,
)

from eeg_adhd_epilepsy.analysis.utils.ensemble import (
    active_proba_columns,
    child_column,
    ensemble,
    evaluate,
)
from eeg_adhd_epilepsy.io.decoding import load_fit_predictions


def _predictions(scores, labels, rows_per_child=3):
    """Epoch rows of a fit: each child's rows share its label and probability."""
    children = np.repeat(np.arange(len(labels)), rows_per_child)
    proba = np.repeat(scores, rows_per_child)
    return pd.DataFrame(
        {
            "Group": children,
            "y_true": np.repeat(labels, rows_per_child),
            "y_proba_0": 1 - proba,
            "y_proba_1": proba,
        }
    )


def test_ensemble_scores_children_on_mean_ranks():
    labels = np.array([0, 0, 0, 1, 1, 1])
    # two fits on different scales; the second ranks child 2 above child 3
    a = unit_predictions(
        _predictions(np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8]), labels), unit="Group", by=()
    ).rename(columns={"Group": "child", "y_true": "y", "y_proba_1": "score"})[
        ["child", "y", "score"]
    ]
    b = unit_predictions(
        _predictions(np.array([0.51, 0.52, 0.56, 0.55, 0.57, 0.58]), labels), unit="Group", by=()
    ).rename(columns={"Group": "child", "y_true": "y", "y_proba_1": "score"})[
        ["child", "y", "score"]
    ]
    assert a.shape == (6, 3) and a["score"].tolist() == pytest.approx(
        [0.1, 0.2, 0.3, 0.6, 0.7, 0.8]
    )
    children = ensemble({"a": a, "b": b})
    assert children["n_fits"].tolist() == [2] * 6
    assert children["score"].tolist() == pytest.approx([1 / 6, 2 / 6, 3.5 / 6, 3.5 / 6, 5 / 6, 1])
    result = evaluate(children, n_permutations=200, n_bootstrap=50)
    assert result["auc"] == pytest.approx(17 / 18)  # one tied pair counts half
    assert result["balanced_accuracy_median_split"] == pytest.approx(5 / 6)
    assert result["auc_p"] < 0.1 and result["n_children"] == 6
    with pytest.raises(ValueError, match="two labels"):
        ensemble({"a": a, "c": a.assign(y=1 - a["y"])})


def _unit(run_root, stem, X, y, groups, *, target):
    cfg = ExperimentConfig(
        task="classification",
        tag=stem,
        random_state=42,
        models={
            "logreg": ClassicalModelConfig(
                estimator="LogisticRegression",
                params={"max_iter": 200},
            )
        },
        cv=CVConfig(
            strategy="stratified_group_kfold",
            n_splits=2,
            shuffle=True,
            random_state=42,
            group_key="group_id",
        ),
        metrics=["accuracy"],
        use_scaler=True,
        n_jobs=1,
        verbose=False,
    )
    meta = pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(len(y))],
            "group_id": groups,
            "Subject": groups,
            "Session": ["01"] * len(y),
        }
    )
    return DecodingUnit(
        experiment_config=cfg,
        X=X,
        y=y,
        output_dir=run_root / "artifacts" / "fits" / stem,
        context={"target": target},
        run_config={"stem": stem, "target": target},
        groups=groups,
        feature_names=[f"f{j}" for j in range(X.shape[1])],
        sample_ids=meta["sample_id"],
        sample_metadata=meta,
        include_p_values=False,
    )


def test_load_fit_predictions_reads_sweeps_and_filters_by_fit_and_status(tmp_path):
    run_root = tmp_path / "run_a"
    rng = np.random.default_rng(7)
    groups = np.repeat([f"c{i}" for i in range(6)], 2)
    y_bin = np.repeat([0, 0, 0, 1, 1, 1], 2)
    X_bin = rng.normal(size=(len(y_bin), 4))
    X_bin[:, 0] += 2.0 * y_bin
    X_bad = X_bin.copy()
    X_bad[0, 0] = np.nan

    # A 3-class sibling fit adds y_proba_2 to predictions.parquet (NaN for binary fits).
    y_tri = np.repeat([0, 0, 1, 1, 2, 2], 2)
    X_tri = rng.normal(size=(len(y_tri), 4))
    X_tri[:, 0] += y_tri

    units = [
        _unit(run_root, "fit_EO_adhd_a", X_bin, y_bin, groups, target="adhd"),
        _unit(run_root, "fit_EO_adhd_b", X_bin * 0.5, y_bin, groups, target="adhd"),
        _unit(run_root, "fit_EO_adhd_bad", X_bad, y_bin, groups, target="adhd"),
        _unit(run_root, "fit_EO_sex_ok", X_tri, y_tri, groups, target="sex"),
    ]
    execute_decoding_sweep(units, [], config={"n_jobs": 1}, output_root=run_root)

    raw_fits = dict(load_fit_predictions(tmp_path, "adhd"))
    key_a = "run_a/artifacts/fits/fit_EO_adhd_a"
    key_b = "run_a/artifacts/fits/fit_EO_adhd_b"
    assert list(raw_fits) == [key_a, key_b]
    for preds in raw_fits.values():
        ucol = "inference_unit" if "inference_unit" in preds.columns else child_column(preds)
        frame = unit_predictions(preds, unit=ucol, by=("fit", "Model"))
        score_col = active_proba_columns(preds)[-1]
        assert len(frame) == 6
        assert set(frame["y_true"]) == {0, 1}
        assert frame[score_col].between(0.0, 1.0).all()
    assert dict(load_fit_predictions(tmp_path, "adhd", exclude="adhd_[ab]")) == {}
    assert list(dict(load_fit_predictions(tmp_path, "adhd", include="run_a/.*adhd_a"))) == [key_a]
