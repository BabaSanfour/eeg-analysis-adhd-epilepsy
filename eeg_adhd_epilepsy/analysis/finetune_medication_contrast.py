#!/usr/bin/env python3
"""Fine-tuned EEG foundation-model medication contrasts (Stage 22 on GPU).

Runs the five core medication contrasts from ``medication_contrast.py``
(``unmedicated_vs_control`` paired with ``medicated_vs_control``,
``medicated_vs_unmedicated``, ``axis``, ``transfer``, and ``drug_transfer``) using
end-to-end fine-tuned foundation models (full fine-tuning or LoRA) on raw 10 s EEG
epochs (7 distinct 5-fold fine-tunes per draw x condition, with ``axis`` using its own
Stage 22 draw).

Draws, labels, covariate floors, indices, summaries, and ``draws.csv`` are delegated to
:func:`eeg_adhd_epilepsy.analysis.medication_contrast.contrasts` via its ``scorer`` hook.
Each completed ``(draw, fit, condition)`` persists its compact child-score table under
``.parts/`` so interrupted or split-draw GPU jobs resume cleanly.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from coco_pipe.decoding import (
    CheckpointConfig,
    CVConfig,
    DeviceConfig,
    Experiment,
    ExperimentConfig,
    LoRAConfig,
    NeuralFineTuneConfig,
    TrainerConfig,
    redact_sensitive,
    safe_group_n_splits,
    write_run_status,
)
from coco_pipe.decoding.foundation_models import (
    check_capability,
    normalize_inclusive_endpoint,
)
from coco_pipe.utils import balanced_sample_weights
from filelock import FileLock

from eeg_adhd_epilepsy.analysis.dataset import build_dataset
from eeg_adhd_epilepsy.analysis.medication_contrast import (
    Scorer,
    contrasts,
    widen_group_filters,
)
from eeg_adhd_epilepsy.analysis.universal_brain_backend import (
    is_universal_brain_model,
    register_universal_brain,
    validate_ubm_container,
)
from eeg_adhd_epilepsy.analysis.utils.common import require_config
from eeg_adhd_epilepsy.analysis.utils.decoding import (
    MedicationContrastPlan,
    build_loader_args,
    build_medication_contrast_plan,
    oof_predictions,
    prepare_decoding_scope,
    resolve_decoding_paths,
    two_label_children,
)
from eeg_adhd_epilepsy.analysis.utils.ensemble import child_scores
from eeg_adhd_epilepsy.utils.artifacts import write_text_atomic
from eeg_adhd_epilepsy.utils.config import resolve_cli_config

logger = logging.getLogger(__name__)
register_universal_brain()

_PART_COLUMNS = ["child", "role", "score"]
CORE_CONTRASTS = (
    "unmedicated_vs_control",
    "medicated_vs_unmedicated",
    "axis",
    "transfer",
    "drug_transfer",
)
_FIT_OFFSETS = {
    "unmedicated_vs_control_ref": 1000,
    "unmedicated_vs_control_drawn": 1500,
    "medicated_vs_unmedicated": 2000,
    "axis": 3000,
    "transfer": 4000,
    "drug_transfer_ref": 5000,
    "drug_transfer_other": 5500,
}


class _MissingPart(Exception):
    """Raised by the cache-only scorer when a split-draw part has not been written yet."""


class FineTuneFitError(Exception):
    """Raised when a fine-tune fit fails so ``contrasts`` aborts instead of skipping."""


@dataclass
class ConditionWindows:
    """Raw EEG epoch windows and child IDs for one condition (EO or EC)."""

    X: np.ndarray
    child_id: np.ndarray
    sfreq: float
    ch_names: list[str]


@dataclass
class FinetuneMedicationContrastPlan(MedicationContrastPlan):
    """Stage 22 plan extended with the single fine-tuned foundation model and mode."""

    model_cfg: dict[str, Any] = field(default_factory=dict)
    model_name: str = ""
    train_mode: str = ""
    n_splits: int = 5
    finetune_config: dict[str, Any] = field(default_factory=dict)


def _extend_plan(config: Mapping[str, Any]) -> FinetuneMedicationContrastPlan:
    models = require_config(dict(config), "models", expected_type=list)
    if len(models) != 1:
        raise ValueError(f"Expected exactly one model in config['models']; got {len(models)}.")
    train_modes = require_config(dict(config), "train_modes", expected_type=list, cast_str=True)
    if len(train_modes) != 1:
        raise ValueError(
            f"Expected exactly one train_mode in config['train_modes']; got {train_modes}."
        )
    floor_cfg = {
        **config,
        "models": dict(require_config(dict(config), "covariate_model", expected_type=dict)),
        "tuning": dict(config.get("covariate_tuning") or {}),
    }
    base = build_medication_contrast_plan(floor_cfg, require_embedding_models=False)
    model_cfg = dict(models[0])
    return FinetuneMedicationContrastPlan(
        **vars(base),
        model_cfg=model_cfg,
        model_name=str(model_cfg.get("name", model_cfg["model_key"])),
        train_mode=train_modes[0],
        n_splits=int((config.get("cv") or {}).get("n_splits", 5)),
        finetune_config=dict(config),
    )


def load_condition_windows(
    config: Mapping[str, Any],
    plan: FinetuneMedicationContrastPlan,
    metadata: pd.DataFrame | None = None,
) -> tuple[dict[str, ConditionWindows], pd.DataFrame]:
    """Load raw EEG epoch windows per condition and deduplicated child metadata.

    Enforces one earliest recording per child (via ``build_dataset``), minimum windows
    per child, inclusive-endpoint window normalization, and drops any child carrying
    two medication/group labels across conditions (matching Stage 22).
    """
    label_columns = list(
        dict.fromkeys(
            [
                *(c for filters in plan.groups.values() for c in filters),
                *(c for filters in plan.drugs.values() for c in filters),
            ]
        )
    )
    columns = list(dict.fromkeys([*label_columns, *plan.covariates]))
    model_cfg = plan.model_cfg
    model_key = str(model_cfg["model_key"])

    loader_args = build_loader_args(
        config,
        input_mode="raw",
        layout_mode="sensor",
        segment_duration=float(model_cfg["segment_duration"]),
        overlap=float(model_cfg["overlap"]),
        use_derivatives=bool(model_cfg["use_derivatives"]),
    )
    loader_args.representation = "epoch"
    loader_args.matched = False
    if "units" in model_cfg:
        loader_args.units = str(model_cfg["units"])
    if not is_universal_brain_model(model_key):
        loader_args.ubm_epochs_root = None

    windows: dict[str, ConditionWindows] = {}
    rows: list[pd.DataFrame] = []
    group_col = str(plan.target.get("group_col", config.get("group_col", "patient_group_id")))

    for condition in plan.conditions:
        container = build_dataset(loader_args, metadata, condition, target_col=None)
        if is_universal_brain_model(model_key):
            validate_ubm_container(container)
        sfreq = float(container.meta["sfreq"])
        container, window_reason = normalize_inclusive_endpoint(
            container,
            segment_duration=float(model_cfg["segment_duration"]),
            expected_sfreq=sfreq,
            model_key=model_key,
            on_mismatch=model_cfg["window_mismatch_policy"],
        )
        if container is None:
            raise RuntimeError(f"Window length mismatch for {model_key}: {window_reason}")
        selected, _, _, scope_meta, _ = prepare_decoding_scope(
            container,
            plan.target,
            scope=condition,
            group_col=group_col,
            session_col=str(config.get("session_col", "session")),
            subject_col=str(config["subject_col"]),
            requested_splits=plan.n_splits,
        )
        child = scope_meta["group_id"].astype(str).to_numpy()
        cond_short = condition.split("_")[0]
        windows[cond_short] = ConditionWindows(
            X=np.asarray(selected.X, dtype=np.float32),
            child_id=child,
            sfreq=sfreq,
            ch_names=[str(v) for v in selected.coords["channel"]],
        )
        frame = pd.DataFrame(
            {c: np.asarray(selected.coords[c]).astype(str) for c in columns}, index=child
        )
        rows.append(frame.assign(_child=child).drop_duplicates(["_child", *label_columns])[columns])

    meta = pd.concat(rows)
    two_labels = two_label_children(
        meta.index, meta[label_columns].itertuples(index=False, name=None)
    )
    if two_labels:
        logger.warning("%d children with two labels left out: %s", len(two_labels), two_labels)
        drop_set = set(two_labels)
        for cond_short, cw in list(windows.items()):
            keep = np.asarray([c not in drop_set for c in cw.child_id], dtype=bool)
            windows[cond_short] = ConditionWindows(
                X=cw.X[keep], child_id=cw.child_id[keep], sfreq=cw.sfreq, ch_names=cw.ch_names
            )
        meta = meta.drop(index=two_labels)
    deduped = meta[~meta.index.duplicated()].copy()
    deduped.attrs["n_children_two_labels"] = len(two_labels)
    return windows, deduped


def _fit_condition(
    cond_data: ConditionWindows,
    y_children: pd.Series,
    groups_children: pd.Series | None,
    extra_children: pd.Index | None,
    plan: FinetuneMedicationContrastPlan,
    fit_seed: int,
) -> pd.DataFrame:
    """Fine-tune one condition's 5-fold CV model and score optional outside children."""
    present = pd.Index(pd.unique(cond_data.child_id))
    have = y_children.index.intersection(present)
    ys_child = y_children.loc[have]
    if ys_child.nunique() < 2 or ys_child.value_counts().min() < plan.n_splits:
        return pd.DataFrame(columns=_PART_COLUMNS)

    gs_child = (
        groups_children.loc[have].astype(str)
        if groups_children is not None
        else pd.Series(have.astype(str), index=have)
    )
    if safe_group_n_splits(ys_child, gs_child, requested=plan.n_splits) < plan.n_splits:
        return pd.DataFrame(columns=_PART_COLUMNS)

    train_mask = np.isin(cond_data.child_id, have.to_numpy())
    X_fit = cond_data.X[train_mask]
    child_fit = cond_data.child_id[train_mask]
    y_fit = ys_child.reindex(child_fit).to_numpy(dtype=int)
    g_fit = gs_child.reindex(child_fit).to_numpy()
    ft_cfg = plan.finetune_config
    sw_fit = (
        balanced_sample_weights(y_fit, child_fit)
        if ft_cfg.get("sample_weight") == "group"
        else None
    )

    X_extra, child_extra = None, None
    if extra_children is not None:
        extra_have = extra_children.intersection(present)
        if len(extra_have):
            extra_mask = np.isin(cond_data.child_id, extra_have.to_numpy())
            X_extra = cond_data.X[extra_mask]
            child_extra = cond_data.child_id[extra_mask]

    model_cfg = plan.model_cfg
    trainer = {
        **ft_cfg["training_defaults"][plan.train_mode],
        **model_cfg["trainer"][plan.train_mode],
    }
    neural = NeuralFineTuneConfig(
        model_key=str(model_cfg["model_key"]),
        backend=model_cfg["backend"],
        train_mode=plan.train_mode,
        trainer=TrainerConfig(**trainer),
        device=DeviceConfig(device=model_cfg.get("device", ft_cfg["device"])),
        checkpoints=CheckpointConfig(output_dir=None),
        lora=(LoRAConfig(**model_cfg["lora"]) if plan.train_mode == "lora" else None),
        sfreq=cond_data.sfreq,
        ch_names=cond_data.ch_names,
        backend_kwargs=dict(model_cfg["backend_kwargs"]),
        class_weight=ft_cfg.get("class_weight"),
    )
    group_key = "match_pair" if groups_children is not None else "group_id"
    exp_cfg = ExperimentConfig(
        task="classification",
        tag=f"{plan.model_name}_{plan.train_mode}",
        random_state=fit_seed,
        models={f"{plan.model_name}_{plan.train_mode}": neural},
        cv=CVConfig(
            strategy="stratified_group_kfold",
            n_splits=plan.n_splits,
            shuffle=True,
            random_state=fit_seed,
            group_key=group_key,
        ),
        metrics=["roc_auc"],
        use_scaler=False,
        sample_weight=None,
        return_estimator=False,
        n_jobs=1,
        verbose=bool(ft_cfg.get("verbose", False)),
    )
    sample_metadata = pd.DataFrame(
        {
            "Subject": child_fit,
            "Session": "01",
            "group_id": child_fit,
            "match_pair": g_fit,
        }
    )
    result = Experiment(exp_cfg).run(
        X_fit,
        y_fit,
        groups=g_fit,
        feature_names=cond_data.ch_names,
        sample_metadata=sample_metadata,
        inferential_unit="Group_id",
        sample_weight=sw_fit,
        X_extra=X_extra,
    )
    oof = child_scores(oof_predictions(result))
    parts = [
        pd.DataFrame({"child": oof["child"].astype(str), "role": "oof", "score": oof["score"]})
    ]
    if X_extra is not None and child_extra is not None:
        extra_proba = result.get_extra_predictions(aggregate="mean")
        extra_scores = pd.Series(extra_proba[:, -1], index=child_extra).groupby(level=0).mean()
        parts.append(
            pd.DataFrame(
                {
                    "child": extra_scores.index.astype(str),
                    "role": "extra",
                    "score": extra_scores.to_numpy(dtype=float),
                }
            )
        )
    del result
    gc.collect()
    return pd.concat(parts, ignore_index=True)


def _write_part(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _unpack_part(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series | None]:
    oof_df = frame[frame["role"] == "oof"]
    oof = pd.Series(oof_df["score"].to_numpy(dtype=float), index=oof_df["child"].astype(str))
    extra_df = frame[frame["role"] == "extra"]
    extra = (
        pd.Series(extra_df["score"].to_numpy(dtype=float), index=extra_df["child"].astype(str))
        if not extra_df.empty
        else None
    )
    return oof, extra


def _make_scorer(
    windows: Mapping[str, ConditionWindows],
    plan: FinetuneMedicationContrastPlan,
    parts_dir: Path,
    *,
    overwrite: bool = False,
    cache_only: bool = False,
) -> Scorer:
    """Build the ``(y, groups, outside, (draw, fit, cond))`` scorer with ``.parts/`` caching."""

    def score(
        y: pd.Series,
        groups: pd.Series | None,
        outside: pd.Index | None,
        key: tuple[int, str, str],
    ) -> tuple[pd.Series, pd.Series | None]:
        draw, fit, cond = key
        part_path = parts_dir / f"draw{draw}_{fit}_{cond}.parquet"
        if part_path.is_file() and (cache_only or not overwrite):
            return _unpack_part(pd.read_parquet(part_path))
        if cache_only:
            raise _MissingPart(f"missing {part_path.name}")
        fit_seed = plan.random_state + _FIT_OFFSETS[fit] + draw
        try:
            frame = _fit_condition(windows[cond], y, groups, outside, plan, fit_seed)
        except Exception as exc:
            raise FineTuneFitError(
                f"Fine-tune fit failed for draw={draw}, fit={fit}, cond={cond}: {exc}"
            ) from exc
        _write_part(part_path, frame)
        return _unpack_part(frame)

    return score


def run(
    config: dict[str, Any],
    *,
    draws: Sequence[int] | None = None,
    summarize_only: bool = False,
) -> Path:
    """Execute fine-tuned medication contrasts for one ``(cohort, desc, model, train_mode)``."""
    config = widen_group_filters({"session_col": "session", "n_jobs": 1, **config})
    plan = _extend_plan(config)
    _, derivative_root, _, metadata, *_ = resolve_decoding_paths(
        config, input_mode="finetune_medication_contrast"
    )
    derivative_root.mkdir(parents=True, exist_ok=True)
    parts_dir = derivative_root / ".parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    write_text_atomic(
        derivative_root / "config_used.yaml",
        yaml.safe_dump(redact_sensitive(config), sort_keys=False),
    )

    windows, meta = load_condition_windows(config, plan, metadata=metadata)
    active_draws: list[int] | None = None
    if draws is not None:
        active_draws = [int(d) for d in draws]
        bad_draws = [d for d in active_draws if d < 0 or d >= plan.n_draws]
        if bad_draws:
            raise ValueError(f"Requested draws {bad_draws} outside 0..{plan.n_draws - 1}.")

    summary: dict[str, Any] | None = None
    draws_frame: pd.DataFrame | None = None

    if not summarize_only:
        sample_cw = next(iter(windows.values()))
        capability = check_capability(
            str(plan.model_cfg["model_key"]),
            train_mode=plan.train_mode,
            sfreq=sample_cw.sfreq,
            ch_names=sample_cw.ch_names,
            backend=plan.model_cfg["backend"],
            backend_kwargs=plan.model_cfg["backend_kwargs"],
        )
        if capability.status != "available":
            raise RuntimeError(capability.reason)
        scorer = _make_scorer(
            windows, plan, parts_dir, overwrite=bool(config.get("overwrite", False))
        )
        run_summary, run_draws = contrasts(
            {}, meta, plan, n_jobs=1, scorer=scorer, include=CORE_CONTRASTS, draws=active_draws
        )
        if active_draws is None or active_draws == list(range(plan.n_draws)):
            summary, draws_frame = run_summary, run_draws

    with FileLock(str(derivative_root / ".summarize.lock")):
        if summary is None or draws_frame is None:
            cache_scorer = _make_scorer(windows, plan, parts_dir, cache_only=True)
            try:
                summary, draws_frame = contrasts(
                    {}, meta, plan, n_jobs=1, scorer=cache_scorer, include=CORE_CONTRASTS
                )
            except _MissingPart as missing:
                if summarize_only:
                    raise FileNotFoundError(
                        f"Cannot summarize {derivative_root}: {missing}."
                    ) from None
                logger.info("Saved partial draws under %s (%s).", derivative_root, missing)
                return derivative_root

        summary["n_children_two_labels"] = int(meta.attrs.get("n_children_two_labels", 0))
        summary["model_key"] = plan.model_name
        summary["train_mode"] = plan.train_mode
        write_text_atomic(derivative_root / "draws.csv", draws_frame.to_csv(index=False))
        write_text_atomic(derivative_root / "summary.json", json.dumps(summary, indent=2) + "\n")
        write_run_status(derivative_root, "SUCCESS")
        logger.info("Fine-tuned medication contrasts written to %s", derivative_root)
    return derivative_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cohort_config", required=True, help="Cohort config (configs/cohorts/).")
    parser.add_argument(
        "--analysis_config",
        default="configs/analyses/decoding/finetune_medication_contrast.yaml",
        help="Analysis config.",
    )
    parser.add_argument("--bids_root", default=None)
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--desc", default="base", help="Epoch variant: base or baserejected.")
    parser.add_argument("--derivative_root", default=None)
    parser.add_argument("--model_key", default=None, help="Run one model of the analysis config.")
    parser.add_argument(
        "--train_mode", default=None, help="Run one train mode (full or lora) of the config."
    )
    parser.add_argument("--n_draws", type=int, default=None, help="Total number of matched draws.")
    parser.add_argument(
        "--draws",
        nargs="+",
        type=int,
        default=None,
        help="Subset of draw indices (0..n_draws-1) to run in this job.",
    )
    parser.add_argument(
        "--match",
        default=None,
        help="Comma-separated covariates to match draws on, or 'none' for random draws.",
    )
    parser.add_argument(
        "--ubm_epochs_root",
        default=None,
        help="Optional directory holding pre-adapted consolidated 8 s Universal Brain epochs.",
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Refit existing .parts/ files instead of resuming.",
    )
    parser.add_argument(
        "--summarize_only",
        action="store_true",
        help="Skip fitting and write summary.json/draws.csv from existing .parts/.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = resolve_cli_config(
        cohort_config=args.cohort_config,
        analysis_config=args.analysis_config,
        bids_root=args.bids_root,
        desc=args.desc,
        metadata=args.metadata,
        derivative_root=args.derivative_root,
        overwrite=args.overwrite,
    )
    if args.n_draws is not None:
        config["n_draws"] = args.n_draws
    if args.match is not None:
        config["match"] = (
            []
            if args.match.strip().lower() in ("", "none")
            else [c.strip() for c in args.match.split(",") if c.strip()]
        )
    if args.ubm_epochs_root:
        config["ubm_epochs_root"] = args.ubm_epochs_root

    models = list(config["models"])
    if args.model_key:
        models = [m for m in models if str(m.get("name", m["model_key"])) == args.model_key]
        if not models:
            parser.error(f"model_key '{args.model_key}' is not declared in the analysis config.")

    train_modes = list(config["train_modes"])
    if args.train_mode:
        if args.train_mode not in train_modes:
            parser.error(f"train_mode '{args.train_mode}' is not in {train_modes}.")
        train_modes = [args.train_mode]

    for model_cfg in models:
        for train_mode in train_modes:
            run(
                {**config, "models": [model_cfg], "train_modes": [train_mode]},
                draws=args.draws,
                summarize_only=args.summarize_only,
            )


if __name__ == "__main__":
    main()
