"""Child-level scoring shared by the ensemble, child-level and medication-contrast runs.

Out-of-fold predictions become one score per child (:func:`child_scores`); scores of
several fits are combined by mean rank (:func:`ensemble`, :func:`late_fusion`) and scored
on children (:func:`evaluate`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from coco_pipe.decoding import aggregate_predictions_for_inference, rank_average
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

__all__ = [
    "child_column",
    "child_multiclass_scores",
    "child_scores",
    "ensemble",
    "evaluate",
    "late_fusion",
    "multiclass_ovr_auc",
    "ranked_auc",
]


def child_column(predictions: pd.DataFrame) -> str:
    """Child-ID column in *predictions*: ``Group_id`` when present, else ``Group``."""
    if "Group_id" in predictions.columns and predictions["Group_id"].notna().any():
        return "Group_id"
    return "Group"


def proba_columns(predictions: pd.DataFrame) -> list[str]:
    """Return sorted ``y_proba_*`` column names or raise if none exist."""
    proba = sorted(
        (c for c in predictions if c.startswith("y_proba_")),
        key=lambda c: int(c.rsplit("_", 1)[-1]),
    )
    if not proba:
        raise ValueError("The predictions hold no class probabilities (y_proba_*).")
    return proba


def _unit_predictions(predictions: pd.DataFrame, proba: list[str]) -> pd.DataFrame:
    col = child_column(predictions)
    within = bool(
        "y_true" in predictions
        and not predictions.empty
        and int(predictions.groupby(col, sort=False)["y_true"].nunique().max()) > 1
    )
    if "inference_unit" in predictions:
        unit_col, frame = "inference_unit", predictions
    elif within:
        unit_col = "_inference_unit"
        frame = predictions.assign(
            _inference_unit=predictions[col].astype(str)
            + "__"
            + predictions["y_true"].astype(int).astype(str)
        )
    else:
        unit_col, frame = col, predictions
    if len(proba) > 2:
        agg_d = {"y_true": "first", **{c: "mean" for c in proba}}
        return (
            frame.groupby(unit_col, sort=False, observed=True)
            .agg(agg_d)
            .reset_index()
            .rename(columns={unit_col: "InferentialUnitID"})
        )
    return aggregate_predictions_for_inference(
        frame,
        metric="roc_auc",
        task="classification",
        unit_of_inference=unit_col,
        custom_aggregation="mean",
    )


def child_scores(predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per inference unit of a fit's predictions: label and mean positive-class score."""
    proba = proba_columns(predictions)
    agg = _unit_predictions(predictions, proba)
    return pd.DataFrame(
        {"child": agg["InferentialUnitID"], "y": agg["y_true"], "score": agg[proba[-1]]}
    )


def child_multiclass_scores(predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per child with averaged class probabilities across ``y_proba_*`` columns."""
    proba = proba_columns(predictions)
    agg = _unit_predictions(predictions, proba)
    return pd.DataFrame(
        {
            "child": agg["InferentialUnitID"],
            "y": agg["y_true"],
            **{c: agg[c].to_numpy(float) for c in proba},
        }
    )


def multiclass_ovr_auc(proba: np.ndarray, labels: np.ndarray) -> float:
    """Mean one-against-the-rest ROC-AUC across observed classes."""
    arr, y = np.asarray(proba, np.float64), np.asarray(labels, int)
    classes = np.unique(y)
    if len(classes) < 2 or arr.ndim != 2 or arr.shape[1] < len(classes):
        return float("nan")
    aucs = [float(ranked_auc(arr[:, int(c)], (y == c).astype(np.int8))) for c in sorted(classes)]
    return float(np.mean(aucs)) if all(np.isfinite(aucs)) else float("nan")


def ensemble(fits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean rank per child over ``fits`` (name -> :func:`child_scores`)."""
    frames = {name: frame.set_index("child") for name, frame in fits.items()}
    labels = pd.concat([frame["y"] for frame in frames.values()]).groupby(level=0)
    n_labels = labels.nunique()
    if (n_labels > 1).any():
        bad = list(n_labels.index[n_labels > 1])
        raise ValueError(f"Children with two labels across fits: {bad}")
    ranks = rank_average({name: frame["score"] for name, frame in frames.items()})
    out = ranks.join(labels.first().rename("y")).sort_index().rename_axis("child")
    return out.reset_index()[["child", "y", "score", "n_fits"]]


def ranked_auc(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Tie-averaged Mann-Whitney ROC-AUC for 1D/2D score rows and 1D/2D binary label vectors."""
    arr, lab = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    ranks = rankdata(np.atleast_2d(arr), axis=-1, nan_policy="omit")
    y_t = np.atleast_2d(lab).T
    finite = np.isfinite(ranks)
    n1, n0 = finite @ y_t, finite @ (1.0 - y_t)
    denom = n1 * n0
    out = np.where(
        denom > 0,
        (np.where(finite, ranks, 0.0) @ y_t - n1 * (n1 + 1.0) / 2.0) / np.maximum(denom, 1.0),
        np.nan,
    )
    if arr.ndim == 1:
        out = out[0]
    return out[..., 0] if lab.ndim == 1 else out


def evaluate(
    children: pd.DataFrame, n_permutations: int = 2000, n_bootstrap: int = 1000, seed: int = 0
) -> dict[str, float]:
    """AUC (one-sided permutation p, bootstrap 95 % interval) and median-split balanced accuracy."""
    y = children["y"].to_numpy(dtype=int)
    score = children["score"].to_numpy(dtype=float)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("evaluate needs both labels 0 and 1.")
    rng = np.random.default_rng(seed)
    observed = float(ranked_auc(score, y))
    null = (
        ranked_auc(score, rng.permuted(np.tile(y, (n_permutations, 1)), axis=1))
        if n_permutations > 0
        else np.array([], dtype=float)
    )
    boots = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            boots.append(roc_auc_score(y[idx], score[idx]))
    return {
        "n_children": len(y),
        "positive_share": float(y.mean()),
        "auc": observed,
        "auc_ci_low": float(np.percentile(boots, 2.5)) if boots else float("nan"),
        "auc_ci_high": float(np.percentile(boots, 97.5)) if boots else float("nan"),
        "auc_p": (
            float((1 + (null >= observed).sum()) / (n_permutations + 1))
            if n_permutations > 0
            else float("nan")
        ),
        "balanced_accuracy_median_split": float(
            balanced_accuracy_score(y, (score > np.median(score)).astype(int))
        ),
    }


def late_fusion(scores: dict[str, pd.Series]) -> pd.Series:
    """Mean rank (0-1) per child over the given out-of-fold score Series."""
    return rank_average(scores)["score"]
