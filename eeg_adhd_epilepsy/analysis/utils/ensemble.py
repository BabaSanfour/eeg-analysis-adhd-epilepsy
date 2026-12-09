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

__all__ = ["child_column", "child_scores", "ensemble", "evaluate", "late_fusion"]


def child_column(predictions: pd.DataFrame) -> str:
    """Child-ID column in *predictions*: ``Group_id`` when present, else ``Group``."""
    if "Group_id" in predictions.columns and predictions["Group_id"].notna().any():
        return "Group_id"
    return "Group"


def child_scores(predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per child of a fit's predictions: its label and mean positive-class probability."""
    proba = sorted(
        (column for column in predictions if column.startswith("y_proba_")),
        key=lambda c: int(c.rsplit("_", 1)[-1]),
    )
    if not proba:
        raise ValueError("The predictions hold no class probabilities (y_proba_*).")
    agg = aggregate_predictions_for_inference(
        predictions,
        metric="roc_auc",
        task="classification",
        unit_of_inference=child_column(predictions),
        custom_aggregation="mean",
    )
    return pd.DataFrame(
        {"child": agg["InferentialUnitID"], "y": agg["y_true"], "score": agg[proba[-1]]}
    )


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


def evaluate(
    children: pd.DataFrame, n_permutations: int = 2000, n_bootstrap: int = 1000, seed: int = 0
) -> dict[str, float]:
    """AUC (one-sided permutation p, bootstrap 95 % interval) and median-split balanced accuracy."""
    y = children["y"].to_numpy(dtype=int)
    score = children["score"].to_numpy(dtype=float)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("evaluate needs both labels 0 and 1.")
    rng = np.random.default_rng(seed)
    n1 = int(y.sum())
    n0 = len(y) - n1
    ranks = rankdata(score)

    def auc(labels: np.ndarray) -> np.ndarray:  # Mann-Whitney U / (n1 n0), ties count half
        return ((labels * ranks).sum(axis=-1) - n1 * (n1 + 1) / 2) / (n1 * n0)

    observed = float(auc(y))
    null = auc(rng.permuted(np.tile(y, (n_permutations, 1)), axis=1))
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
