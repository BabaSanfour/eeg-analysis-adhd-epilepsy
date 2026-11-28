#!/usr/bin/env python3
"""Child-level decoding: one example per child, built from all of its windows.

Window-level training gives every window its child's label, so a model lowers its loss by
recognising the training children. Here each child is one example, and its label is used once:

- **mean**: the child's mean frozen embedding in EO, in EC and their difference (EC - EO);
  each block is standardised and reduced by PCA inside the fold, then a logistic regression.
- **attention**: a gated-attention network (Ilse et al. 2018) pools all of a child's EO and
  EC windows into one vector and classifies it, with one loss per child; the attention weights
  say which windows carry the decision.
- **descriptors**: the child's recording descriptors in EO, in EC and their difference, either
  summarised (each measure averaged over sensors) or reduced by fold-local PCA.
- **early fusion**: the descriptor and embedding blocks in one logistic regression.
- **late fusion**: the rank average of the separate models' out-of-fold scores.

Every method uses the same children and the same stratified 5-fold split, so all scores are
out-of-fold and comparable; each is scored with :func:`ensemble.evaluate` (child-level AUC
with permutation p and bootstrap interval, balanced accuracy at the median split).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.decoding import (
    ClassicalModelConfig,
    CVConfig,
    EstimatorSpec,
    Experiment,
    ExperimentConfig,
    ReducerConfig,
    TuningConfig,
    ensemble_predictions,
    list_capabilities,
    register_estimator,
    register_estimator_spec,
    stack_oof_predictions,
)
from coco_pipe.io import DataContainer
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eeg_adhd_epilepsy.analysis.ensemble import evaluate

logger = logging.getLogger(__name__)

CONDITIONS = ("EO_baseline", "EC_baseline")
_MIL_ESTIMATOR_NAME = "GatedAttentionMIL"


# ---------------------------------------------------------------- child-level blocks


def child_blocks(X: np.ndarray, child: np.ndarray, condition: np.ndarray, name: str) -> dict:
    """Per-child mean of ``X`` in EO and in EC (each child that has it), and EC - EO."""
    frame = pd.DataFrame(np.asarray(X, dtype=float))
    frame["child"], frame["condition"] = np.asarray(child).astype(str), np.asarray(condition)
    means = {
        c: g.drop(columns="condition").groupby("child").mean()
        for c, g in frame.groupby("condition")
    }
    eo, ec = means[CONDITIONS[0]], means[CONDITIONS[1]]
    both = eo.index.intersection(ec.index)
    return {f"{name}_EO": eo, f"{name}_EC": ec, f"{name}_EC-EO": ec.loc[both] - eo.loc[both]}


def _blocks_container(
    blocks: dict[str, pd.DataFrame],
    index: pd.Index,
    fold_vals: np.ndarray | None = None,
) -> DataContainer:
    """Build a :class:`DataContainer` from *blocks* aligned to *index*."""
    parts, labels = [], []
    for name, block in blocks.items():
        aligned = block.loc[index]
        parts.append(aligned.to_numpy(dtype=float))
        labels.extend([name] * aligned.shape[1])
    X = np.hstack(parts)
    coords: dict[str, Any] = {
        "feature": np.array([f"f{j}" for j in range(X.shape[1])], dtype=object),
        "feature_block": np.array(labels, dtype=object),
    }
    if fold_vals is not None:
        coords["fold"] = np.asarray(fold_vals)
    return DataContainer(X=X, dims=("obs", "feature"), coords=coords, ids=index.to_numpy())


def _fold_array(
    folds: list[tuple[np.ndarray, np.ndarray]] | pd.Series, index: pd.Index
) -> np.ndarray:
    """Convert outer fold splits or a fold Series into a ``PredefinedSplit`` fold array."""
    if isinstance(folds, pd.Series):
        return folds.loc[index].to_numpy(dtype=int)
    arr = np.full(len(index), -1, dtype=int)
    for k, (_, test) in enumerate(folds):
        arr[test] = k
    return arr


def linear_experiment_config(
    n_components: int | None | dict[str, int | None] = 10,
    *,
    cv: CVConfig | None = None,
    return_estimator: bool = False,
    seed: int = 0,
) -> ExperimentConfig:
    """Standardised (+ optional per-block PCA) LogisticRegression with inner AUC tuning."""
    use_pca = (
        any(v is not None for v in n_components.values())
        if isinstance(n_components, dict)
        else n_components is not None
    )
    return ExperimentConfig(
        models={
            "lr": ClassicalModelConfig(
                estimator="LogisticRegression",
                params={
                    "solver": "lbfgs",
                    "class_weight": "balanced",
                    "max_iter": 5000,
                    "random_state": seed,
                },
            )
        },
        grids={"lr": {"alpha": [1e3, 1e2, 1e1, 1.0, 1e-1]}},
        cv=cv or CVConfig(strategy="predefined", fold_col="fold"),
        tuning=TuningConfig(
            enabled=True,
            search_type="grid",
            scoring="roc_auc",
            n_jobs=1,
            cv=CVConfig(strategy="stratified", n_splits=3, shuffle=True, random_state=seed),
        ),
        use_scaler=True,
        reducer=ReducerConfig(enabled=use_pca, n_components=n_components, random_state=seed)
        if use_pca
        else ReducerConfig(enabled=False),
        return_estimator=return_estimator,
        metrics=["accuracy"],
        n_jobs=1,
        verbose=False,
    )


def linear_scores(
    blocks: dict[str, pd.DataFrame],
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]] | pd.Series,
    n_components: int | None | dict[str, int | None] = 10,
    seed: int = 0,
) -> pd.Series:
    """Out-of-fold scores of a logistic regression on standardised (and PCA-reduced) blocks.

    Each block is scaled, and reduced to ``n_components`` (``None``: kept whole; a dict gives
    it per block name) on the training children only; the inverse regularisation is chosen
    by inner CV on the AUC.
    """
    fold_vals = _fold_array(folds, y.index)
    ids = y.index.to_numpy()
    container = _blocks_container(blocks, y.index, fold_vals=fold_vals)
    cfg = linear_experiment_config(n_components=n_components, seed=seed)
    res = Experiment(cfg).run(container, y.to_numpy(), groups=ids, sample_ids=ids)
    preds = res.get_predictions()
    return pd.Series(preds["y_proba_1"].to_numpy(), index=preds["SampleID"]).reindex(y.index)


def late_fusion(scores: dict[str, pd.Series]) -> pd.Series:
    """Mean rank (0-1) over the given out-of-fold score columns."""
    fits = {
        name: pd.DataFrame({"unit": s.index, "score": s.to_numpy(dtype=float)})
        for name, s in scores.items()
    }
    ens = ensemble_predictions(fits, unit_col="unit", score_col="score")
    return pd.Series(ens["score"].to_numpy(), index=ens["unit"])


def stacked_scores(
    inputs: dict[str, dict[str, pd.DataFrame]],
    widths: dict[str, int | None],
    labels: pd.Series,
    fold: pd.Series,
    seed: int = 0,
) -> pd.Series:
    """Out-of-fold scores of a combiner learnt on the inputs' own out-of-fold scores."""
    specs = {}
    for name, blocks in inputs.items():
        have = labels.index
        for frame in blocks.values():
            have = have.intersection(frame.index)
        specs[name] = (
            _blocks_container(blocks, have),
            linear_experiment_config(n_components=widths[name], seed=seed),
        )
    return stack_oof_predictions(specs, labels, fold, random_state=seed)


# ---------------------------------------------------------------- attention pooling


class GatedAttentionMIL(ClassifierMixin, BaseEstimator):
    """Gated-attention MIL classifier (Ilse et al. 2018) pooling windows per child."""

    def __init__(
        self,
        seeds: tuple[int, ...] = (0, 1, 2),
        n_components: int = 32,
        max_windows: int = 128,
        max_epochs: int = 200,
        patience: int = 20,
        batch_size: int = 32,
    ):
        self.seeds = seeds
        self.n_components = n_components
        self.max_windows = max_windows
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size

    def get_metadata_routing(self):
        requests = super().get_metadata_routing()
        requests.fit.add_auto_request("groups")
        requests.predict.add_auto_request("groups")
        requests.predict_proba.add_auto_request("groups")
        return requests

    def fit(self, X, y, groups=None):
        import torch

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=int)
        child = np.asarray(groups).astype(str)
        feats, is_ec = X[:, :-1], X[:, -1:]
        self.pipe_ = make_pipeline(
            StandardScaler(), PCA(min(self.n_components, feats.shape[1]), random_state=0)
        )
        sample = np.random.default_rng(0).permutation(len(feats))[:50000]
        self.pipe_.fit(feats[sample])
        Z = np.hstack([self.pipe_.transform(feats).astype(np.float32), is_ec])
        rows = pd.Series(np.arange(len(child))).groupby(child, sort=False).apply(np.asarray)
        y_child = pd.Series(y).groupby(child, sort=False).first()
        bags = {c: torch.from_numpy(Z[rows[c]]) for c in y_child.index}
        self.models_ = [
            _fit_attention(
                bags,
                y_child,
                y_child.index,
                seed,
                self.max_windows,
                self.max_epochs,
                self.patience,
                self.batch_size,
            )
            for seed in self.seeds
        ]
        self.classes_ = np.array([0, 1])
        self._last_attention: np.ndarray | None = None
        return self

    def predict_proba(self, X, groups=None):
        import torch

        X = np.asarray(X, dtype=np.float32)
        child = np.asarray(groups).astype(str)
        Z = np.hstack([self.pipe_.transform(X[:, :-1]).astype(np.float32), X[:, -1:]])
        rows = pd.Series(np.arange(len(child))).groupby(child, sort=False).apply(np.asarray)
        order = list(rows.index)
        bags = {c: torch.from_numpy(Z[rows[c]]) for c in order}
        fold_scores, fold_weights = [], []
        for model in self.models_:
            logits, attn = _predict(model, bags, order)
            fold_scores.append(torch.sigmoid(logits).numpy())
            fold_weights.append(attn)
        child_prob = np.mean(fold_scores, axis=0)
        p1 = np.empty(len(X), dtype=float)
        attn_out = np.empty(len(X), dtype=float)
        for i, c in enumerate(order):
            idx = rows[c]
            p1[idx] = child_prob[i]
            attn_out[idx] = np.mean([w[i] for w in fold_weights], axis=0)
        self._last_attention = attn_out
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, groups=None):
        return (self.predict_proba(X, groups=groups)[:, 1] >= 0.5).astype(int)

    def get_artifact_metadata(self):
        return {"attention": self._last_attention}


def _ensure_mil_registered() -> None:
    if _MIL_ESTIMATOR_NAME not in list_capabilities():
        register_estimator(_MIL_ESTIMATOR_NAME)(GatedAttentionMIL)
        register_estimator_spec(
            EstimatorSpec(
                name=_MIL_ESTIMATOR_NAME,
                import_path=f"{__name__}:GatedAttentionMIL",
                family="neural",
                task=("classification",),
                supports_groups=True,
                supports_proba=True,
            )
        )


def attention_scores(
    X: np.ndarray,
    child: np.ndarray,
    condition: np.ndarray,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]] | pd.Series,
    seeds: tuple[int, ...] = (0, 1, 2),
    n_components: int = 32,
    max_windows: int = 128,
    max_epochs: int = 200,
    patience: int = 20,
) -> tuple[pd.Series, pd.DataFrame]:
    """Out-of-fold scores of a gated-attention network over each child's windows.

    Per fold, windows are standardised and reduced by PCA on the training children, and a
    condition flag (EO / EC) is appended; 20 % of the training children stop the training
    (validation AUC). Scores are averaged over ``seeds``. Also returns the attention weight
    of every window of the test children (mean over seeds).
    """
    _ensure_mil_registered()
    child_arr = np.asarray(child).astype(str)
    cond_arr = np.asarray(condition)
    is_ec = (cond_arr == CONDITIONS[1]).astype(np.float32)[:, None]
    X_aug = np.hstack([np.asarray(X, dtype=np.float32), is_ec])
    child_folds = pd.Series(_fold_array(folds, y.index), index=y.index)
    win_folds = child_folds.loc[child_arr].to_numpy()
    win_y = y.loc[child_arr].to_numpy(dtype=int)

    cfg = ExperimentConfig(
        models={
            "attention": ClassicalModelConfig(
                estimator=_MIL_ESTIMATOR_NAME,
                params={
                    "seeds": tuple(seeds),
                    "n_components": n_components,
                    "max_windows": max_windows,
                    "max_epochs": max_epochs,
                    "patience": patience,
                },
            )
        },
        cv=CVConfig(strategy="predefined", fold_col="fold"),
        use_scaler=False,
        metrics=["accuracy"],
        n_jobs=1,
        verbose=False,
    )
    container = DataContainer(
        X=X_aug,
        dims=("obs", "feature"),
        coords={"fold": win_folds},
    )
    res = Experiment(cfg).run(
        container,
        win_y,
        groups=child_arr,
        sample_ids=np.arange(len(child_arr)),
    )
    preds = res.get_predictions()
    scores = preds.groupby("Group")["y_proba_1"].first().reindex(y.index)
    raw = res.raw["attention"]
    weights = [
        pd.DataFrame(
            {
                "child": child_arr[test_idx],
                "window": test_idx,
                "condition": cond_arr[test_idx],
                "attention": meta["artifacts"]["attention"],
            }
        )
        for test_idx, meta in zip(raw["indices"], raw["metadata"], strict=True)
    ]
    return scores, pd.concat(weights, ignore_index=True)


def _attention_net(n_features: int, hidden: int = 64, dropout: float = 0.25):
    import torch
    from torch import nn

    class GatedAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Sequential(
                nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(dropout)
            )
            self.V, self.U = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
            self.w, self.out = nn.Linear(hidden, 1), nn.Linear(hidden, 1)

        def forward(self, x, mask):
            h = self.embed(x)
            a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
            a = a.masked_fill(~mask, float("-inf")).softmax(dim=-1)
            return self.out((a.unsqueeze(-1) * h).sum(dim=1)).squeeze(-1), a

    return GatedAttention()


def _batch(bags: dict, children, rng=None, max_windows: int | None = None):
    import torch

    tensors = []
    for c in children:
        bag = bags[c]
        if rng is not None and max_windows and len(bag) > max_windows:
            bag = bag[torch.from_numpy(rng.choice(len(bag), max_windows, replace=False))]
        tensors.append(bag)
    lengths = torch.tensor([len(t) for t in tensors])
    x = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True)
    return x, torch.arange(x.shape[1])[None, :] < lengths[:, None]


def _predict(model, bags: dict, children) -> tuple[Any, list[np.ndarray]]:
    import torch

    model.eval()
    with torch.no_grad():
        x, mask = _batch(bags, children)
        logits, attn = model(x, mask)
    return logits, [attn[i, : int(mask[i].sum())].numpy() for i in range(len(children))]


def _fit_attention(bags, y, children, seed, max_windows, max_epochs, patience, batch_size=32):
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fit, valid = train_test_split(
        np.asarray(children), test_size=0.2, stratify=y.loc[children], random_state=seed
    )
    y_fit = torch.tensor(y.loc[fit].to_numpy(), dtype=torch.float32)
    positive = float(y_fit.mean())
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - positive) / positive))
    model = _attention_net(next(iter(bags.values())).shape[1])
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state, waited = -np.inf, None, 0
    for _ in range(max_epochs):
        model.train()
        order = rng.permutation(len(fit))
        for start in range(0, len(fit), batch_size):
            idx = order[start : start + batch_size]
            x, mask = _batch(bags, fit[idx], rng, max_windows)
            optimiser.zero_grad()
            loss_fn(model(x, mask)[0], y_fit[idx]).backward()
            optimiser.step()
        logits, _ = _predict(model, bags, valid)
        auc = roc_auc_score(y.loc[valid], logits.numpy())
        if auc > best:
            best, waited = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return model


# ---------------------------------------------------------------- data


def _load_scope(config: dict, input_mode: str, condition: str, eval_spec: dict):
    """Rows, children and binary labels of one condition for ``eval_spec``."""
    from eeg_adhd_epilepsy.analysis.dataset import build_dataset
    from eeg_adhd_epilepsy.analysis.utils.decoding import (
        build_loader_args,
        prepare_decoding_scope,
        resolve_decoding_paths,
    )

    metadata = resolve_decoding_paths(config, input_mode=input_mode)[3]
    loader_args = build_loader_args(config, input_mode=input_mode, layout_mode="flat")
    container = build_dataset(loader_args, metadata, condition, target_col=None)
    selected, y, _, meta, _ = prepare_decoding_scope(
        container,
        eval_spec,
        scope=condition,
        group_col=eval_spec.get("group_col", config.get("group_col", "patient_group_id")),
        session_col=config.get("session_col", "session"),
        subject_col=config["subject_col"],
        requested_splits=5,
    )
    # binary targets are encoded with the positive class as 1
    label = (np.asarray(y) == 1).astype(int)
    return selected, meta["group_id"].astype(str).to_numpy(), label


def _add_labels(labels: dict, children, label) -> None:
    """Add children's labels, refusing a child whose label differs between sources (their
    ids would then name different children)."""
    for child, value in zip(children, label):
        if labels.setdefault(child, value) != value:
            raise ValueError(f"Child {child} has two labels: its ids differ between inputs.")


def load_inputs(args) -> tuple[pd.Series, dict, dict, dict]:
    """Labels per child, embedding windows per model, embedding and descriptor blocks."""
    from eeg_adhd_epilepsy.analysis.utils.common import apply_family_qc_mask
    from eeg_adhd_epilepsy.utils.config import resolve_cli_config

    common = dict(
        cohort_config=args.cohort_config,
        matched=args.matched,
        bids_root=args.bids_root,
        desc=args.desc,
        metadata=args.metadata,
        derivative_root=str(args.output_dir),
    )
    labels, windows, blocks = {}, {}, {}
    for model in args.models:
        config = resolve_cli_config(
            analysis_config=args.embeddings_config,
            embedding_derivative_root=args.embedding_derivative_root,
            embedding_model_key=model,
            representation="epoch",
            **common,
        )
        eval_spec = next(e for e in config["evals"] if e["name"] == args.target)
        parts = []
        for condition in CONDITIONS:
            container, child, label = _load_scope(
                config, "foundation_embeddings", condition, eval_spec
            )
            _add_labels(labels, child, label)
            X = np.asarray(container.X, dtype=np.float32).reshape(len(child), -1)
            parts.append((X, child, np.full(len(child), condition)))
            logger.info(
                "%s %s: %d windows, %d children", model, condition, len(child), len(set(child))
            )
        X, child, condition = (np.concatenate(p) for p in zip(*parts))
        windows[model] = (X, child, condition)
        blocks.update(child_blocks(X, child, condition, model))
    descriptors = {}
    if args.descriptor_table_path:
        config = resolve_cli_config(
            analysis_config=args.descriptors_config,
            descriptor_table_path=str(args.descriptor_table_path),
            representation="recording",
            **common,
        )
        eval_spec = next(e for e in config["evals"] if e["name"] == args.target)
        frames, child, condition, measure = [], [], [], {}
        for cond in CONDITIONS:
            container, ids, label = _load_scope(config, "descriptors", cond, eval_spec)
            # the descriptor QC, as for a flat unit of the classical decoding
            container, keep = apply_family_qc_mask(
                container, list(container.meta.get("family_qc_bad_ids", {})), config.get("qc")
            )
            ids, label = ids[keep], label[keep]
            columns = container.coords["feature"]
            frames.append(pd.DataFrame(container.X, columns=columns))
            measure.update(zip(columns, container.coords["feature_measure"]))
            _add_labels(labels, ids, label)
            child.append(ids)
            condition.append(np.full(len(ids), cond))
        flat = pd.concat(frames, ignore_index=True)
        # no imputation: a column missing in one condition, or with a NaN, is dropped
        flat = flat.loc[:, flat.notna().all()]
        child, condition = np.concatenate(child), np.concatenate(condition)
        summary = flat.T.groupby(pd.Series(measure).loc[flat.columns].to_numpy()).mean().T
        descriptors["summary"] = child_blocks(summary.to_numpy(), child, condition, "desc")
        descriptors["pca"] = child_blocks(flat.to_numpy(), child, condition, "desc")
    return pd.Series(labels, name="y"), windows, blocks, descriptors


# ---------------------------------------------------------------- run


CONDITION_SETS = {
    "EO": ("EO",),
    "EC": ("EC",),
    "EC-EO": ("EC-EO",),
    "EO+EC": ("EO", "EC"),
    "EO+EC+diff": ("EO", "EC", "EC-EO"),
}


def run(labels, windows, blocks, descriptors, n_permutations=1000, seeds=(0, 1, 2)):
    """Every combination, each on every child that has its inputs; returns scores, summary
    and attention weights.
    """
    models = list(windows)
    sources = {
        m: {k.removeprefix(f"{m}_"): v for k, v in blocks.items() if k.startswith(f"{m}_")}
        for m in models
    }
    for kind, desc in descriptors.items():
        sources[f"desc-{kind}"] = {k.removeprefix("desc_"): v for k, v in desc.items()}
    for source, frames in sources.items():
        logger.info("%s children: %s", source, {c: len(f) for c, f in frames.items()})
    labels = labels.sort_index().astype(int)
    fold = pd.Series(-1, index=labels.index)
    splitter = StratifiedKFold(5, shuffle=True, random_state=0)
    for k, (_, test) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
        fold.iloc[test] = k
    logger.info("%d children (%.2f positive)", len(labels), labels.mean())

    def fit(fused: dict, widths) -> pd.Series:
        children = labels.index
        for frame in fused.values():
            children = children.intersection(frame.index)
        return linear_scores(fused, labels.loc[children], fold.loc[children], widths)

    def width(source):  # the summary descriptors enter whole, the rest reduced by PCA
        return None if source == "desc-summary" else 10

    def pick(source, conditions):
        return {f"{source}_{c}": sources[source][c] for c in conditions}

    groups = [[m] for m in models] + ([models] if len(models) > 1 else [])
    kinds = list(descriptors)
    scores, single = {}, {}
    for cname, conditions in CONDITION_SETS.items():
        for source in sources:
            single[source, cname] = fit(pick(source, conditions), width(source))
            scores[f"mean|{cname}|{source}"] = single[source, cname]
        for kind in [None, *kinds]:
            for group in groups:
                if kind is None and len(group) == 1:
                    continue
                parts = group + ([f"desc-{kind}"] if kind else [])
                label = (group[0] if len(group) == 1 else "all") + (f"+desc-{kind}" if kind else "")
                fused = {k: v for part in parts for k, v in pick(part, conditions).items()}
                widths = {k: width(part) for part in parts for k in pick(part, conditions)}
                scores[f"early|{cname}|{label}"] = fit(fused, widths)
                scores[f"late|{cname}|{label}"] = late_fusion({p: single[p, cname] for p in parts})
        logger.info("%s done", cname)

    attention = {}
    bags = {"EO": CONDITIONS[:1], "EC": CONDITIONS[1:], "EO+EC": CONDITIONS}
    for model in models:
        X, child, condition = windows[model]
        child = np.asarray(child).astype(str)
        for bag, conditions in bags.items():
            rows = np.isin(child, labels.index) & np.isin(condition, conditions)
            have = labels.index.intersection(pd.unique(child[rows]))
            scores[f"attention|{bag}|{model}"], weights = attention_scores(
                X[rows], child[rows], condition[rows], labels.loc[have], fold.loc[have], seeds=seeds
            )
            if bag == "EO+EC":
                attention[model] = weights
        logger.info("attention %s done", model)

    headline = {f"{s}-{c}": single[s, c] for s in sources if s != "desc-pca" for c in ("EO", "EC")}
    headline |= {f"attention-{m}": scores[f"attention|EO+EC|{m}"] for m in models}
    scores["late|headline|every-input"] = late_fusion(headline)

    # stacking: a combiner learns how much each input is worth (nested CV)
    per_condition = {
        f"{s}-{c}": (pick(s, (c,)), width(s))
        for s in sources
        if s != "desc-pca"
        for c in ("EO", "EC", "EC-EO")
    }
    for label, names in (
        ("embeddings", [n for n in per_condition if not n.startswith("desc-")]),
        ("every-input", list(per_condition)),
    ):
        if label == "every-input" and not descriptors:
            continue
        scores[f"stack|EO+EC+diff|{label}"] = stacked_scores(
            {n: per_condition[n][0] for n in names},
            {n: per_condition[n][1] for n in names},
            labels,
            fold,
        )
        logger.info("stacking %s done", label)

    table = pd.DataFrame(scores).assign(y=labels).dropna(how="all", subset=list(scores))
    summary = {}
    for name in scores:
        rows = table[name].notna()
        frame = pd.DataFrame(
            {"child": table.index[rows], "y": table["y"][rows], "score": table[name][rows]}
        )
        summary[name] = evaluate(frame, n_permutations=n_permutations)
    return table, summary, attention


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cohort_config", required=True)
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--desc", default="base", choices=["base", "baserejected"])
    parser.add_argument("--target", default="med_adhd_vs_ctrl")
    parser.add_argument("--models", nargs="+", default=["cbramod", "labram", "reve", "luna"])
    parser.add_argument("--bids_root", default=None)
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--embedding_derivative_root", required=True)
    parser.add_argument(
        "--descriptor_table_path", default=None, help="sensor_recording_features.parquet"
    )
    parser.add_argument(
        "--embeddings_config", default="configs/analyses/decoding/foundation_embeddings.yaml"
    )
    parser.add_argument("--descriptors_config", default="configs/analyses/decoding/classical.yaml")
    parser.add_argument("--n_permutations", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n_threads", type=int, default=None)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.n_threads:
        import torch

        torch.set_num_threads(args.n_threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table, summary, attention = run(*load_inputs(args), args.n_permutations, tuple(args.seeds))
    table.to_csv(args.output_dir / "scores.csv", index_label="child")
    for model, frame in attention.items():
        frame.to_csv(args.output_dir / f"attention_{model}.csv", index=False)
    text = json.dumps(summary, indent=2)
    (args.output_dir / "summary.json").write_text(text + "\n")
    for name, r in sorted(summary.items(), key=lambda item: -item[1]["auc"]):
        auc = (
            f"AUC {r['auc']:.3f} [{r['auc_ci_low']:.3f}-{r['auc_ci_high']:.3f}] p {r['auc_p']:.4f}"
        )
        ba = r["balanced_accuracy_median_split"]
        print(f"{name:45s} {auc} BA {ba:.3f} n {r['n_children']}")


if __name__ == "__main__":
    main()
