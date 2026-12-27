"""Child-level scoring shared by the ensemble, child-level and medication-contrast runs.

Scores of several fits are combined by mean rank (:func:`ensemble`) and scored on
children (:func:`evaluate`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from coco_pipe.decoding import proba_columns, rank_average, ranked_auc
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

__all__ = [
    "active_proba_columns",
    "child_column",
    "ensemble",
    "evaluate",
    "unit_column",
]


def active_proba_columns(predictions: pd.DataFrame) -> list[str]:
    """Return probability columns containing at least one non-NaN value."""
    return [c for c in proba_columns(predictions.columns) if predictions[c].notna().any()]


def child_column(predictions: pd.DataFrame) -> str:
    """Child-ID column in *predictions*: ``Group_id`` when present, else ``Group``."""
    if "Group_id" in predictions.columns and predictions["Group_id"].notna().any():
        return "Group_id"
    return "Group"


def unit_column(predictions: pd.DataFrame) -> str:
    """Inference-unit column in *predictions*: ``inference_unit`` when present, else child ID."""
    if "inference_unit" in predictions.columns:
        return "inference_unit"
    return child_column(predictions)


def ensemble(fits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean rank per child over ``fits`` (name -> DataFrame with ``child``, ``y``, ``score``)."""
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
