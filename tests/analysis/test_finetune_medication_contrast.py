"""Public-behaviour tests for fine-tuned EEG foundation-model medication contrasts."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml
from coco_pipe.decoding import Experiment
from coco_pipe.decoding.foundation_models import register_backend, unregister_backend
from coco_pipe.decoding.foundation_models._base import BackendBase
from coco_pipe.io import DataContainer

from eeg_adhd_epilepsy.analysis import finetune_medication_contrast as fmc
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

CONFIG = "configs/analyses/decoding/finetune_medication_contrast.yaml"
COVARIATES = ["epilepsy", "asm_resistant", "autism", "age_group", "sex"]


class _FakeFoundationBackend(BackendBase):
    """Minimal deterministic backend exercising FoundationClassifier + X_extra."""

    def __init__(self, metadata, model, n_outputs, device, train_mode):
        self._metadata = metadata
        self._model = model
        self._n_outputs = n_outputs
        self._device = device
        self._train_mode = train_mode
        self._task = "classification"
        self._feat_dim = 4
        self.signal_metadata_ = None

    @classmethod
    def is_available(cls):
        return True

    @classmethod
    def load(cls, model_key, metadata, n_outputs, device, train_mode, **backend_kwargs):
        import torch
        import torch.nn as nn

        torch.manual_seed(0)
        n_chans = len(backend_kwargs.get("electrode_names") or ["C3", "C4"])

        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Linear(n_chans, 4)
                self.head = nn.Linear(4, n_outputs or 2)

            def forward(self, X):
                return self.head(self.backbone(X.mean(dim=-1)))

        return cls(metadata, TinyModel().to(device), n_outputs, device, train_mode)

    def reset_head(self, n_outputs):
        import torch.nn as nn

        self._model.head = nn.Linear(4, n_outputs).to(self._device)
        self._n_outputs = n_outputs
        return self

    def get_embedding_info(self):
        return self._metadata

    def _get_skorch_module(self):
        import torch.nn as nn

        class Module(nn.Module):
            def __init__(self, backend, output_dim):
                super().__init__()
                self.model = backend._model

            def forward(self, X, sample_weight=None):
                return self.model(X)

        return Module

    def checkpoint_components(self):
        return {"model": self._model}

    def transform(self, X):
        self._validate(X)
        with self._no_grad():
            return self._from_tensor(self._model.backbone(self._to_tensor(X).mean(dim=-1)))

    def predict(self, X):
        if self._net_ is not None:
            return np.asarray(self._net_.predict(X))
        with self._no_grad():
            logits = self._model(self._to_tensor(X))
        return self._from_tensor(logits.argmax(dim=-1))


@pytest.fixture
def fake_backend():
    register_backend("fake_fmc", _FakeFoundationBackend, overwrite=True)
    yield "fake_fmc"
    unregister_backend("fake_fmc")


def _synthetic_windows(seed: int = 0, *, short_cell: bool = False):
    """Raw 3-D EEG windows (3 windows/child) for controls, unmedicated, MPH, and LDX."""
    rng = np.random.default_rng(seed)
    groups = [
        ("control", 60, 0.0),
        ("unmedicated", 12, 2.0),
        ("Methylphenidate", 32, 0.5),
        ("Lisdexamfetamine", 12, 0.5),
    ]
    rows, child_ids, signals = [], [], []
    n_win, n_ch, n_t = 3, 2, 16
    for name, count, shift in groups:
        for _ in range(count):
            cid = f"c{len(rows):03d}"
            rows.append(
                {
                    "adhd": "0" if name == "control" else "1",
                    "psychostimulant": "1"
                    if name in ("Methylphenidate", "Lisdexamfetamine")
                    else "0",
                    "psychostimulant_category": name,
                    "epilepsy": str(rng.integers(2)),
                    "asm_resistant": "0",
                    "autism": "0",
                    "age_group": rng.choice(["5-8", "9-12"]),
                    "sex": rng.choice(["M", "F"]),
                }
            )
            base = rng.normal(scale=0.3, size=(n_win, n_ch, n_t)).astype(np.float32)
            base[:, 0, :] += shift
            signals.append(base)
            child_ids.extend([cid] * n_win)

    meta = pd.DataFrame(rows, index=[f"c{i:03d}" for i in range(len(rows))])
    if short_cell:
        short = (meta.psychostimulant == "1") & (meta.epilepsy == "1") & (meta.age_group == "9-12")
        meta.loc[short, "sex"] = "M"
    meta.attrs["n_children_two_labels"] = 0

    X_base = np.concatenate(signals, axis=0)
    cids = np.asarray(child_ids, dtype=object)
    windows = {
        "EO": fmc.ConditionWindows(
            X=X_base + rng.normal(scale=0.1, size=X_base.shape).astype(np.float32),
            child_id=cids,
            sfreq=200.0,
            ch_names=["C3", "C4"],
        ),
        "EC": fmc.ConditionWindows(
            X=X_base + rng.normal(scale=0.1, size=X_base.shape).astype(np.float32),
            child_id=cids,
            sfreq=200.0,
            ch_names=["C3", "C4"],
        ),
    }
    return windows, meta


def _test_config(tmp_path, backend: str, **overrides):
    cfg = load_yaml_config(CONFIG)
    model_cfg = {
        **cfg["models"][0],
        "backend": backend,
        "device": "cpu",
        "trainer": {
            "full": {
                "max_epochs": 2,
                "batch_size": 16,
                "precision": "fp32",
                "validation_fraction": 0.2,
                "early_stopping_patience": 2,
                "lr": 1e-2,
            },
            "lora": {},
        },
    }
    cfg |= {
        "models": [model_cfg],
        "train_modes": ["full"],
        "conditions": ["EO_baseline", "EC_baseline"],
        "evals": [{"name": "med_adhd_vs_ctrl", "target_col": "combined_diagnosis"}],
        "group_filters": [
            {"adhd": [0], "psychostimulant": [0]},
            {"adhd": [1], "psychostimulant": [1]},
        ],
        "dataset_name": "pooled_01_all_subjects_total",
        "bids_root": str(tmp_path),
        "derivative_root": str(tmp_path / "decoding"),
        "min_group": 10,
        "n_draws": 2,
        "cv": {"n_splits": 3},
        "device": "cpu",
        "verbose": False,
        "covariate_model": {
            "logreg": {
                "estimator": "LogisticRegression",
                "params": {"solver": "lbfgs", "class_weight": "balanced", "max_iter": 1000},
                "grid": {"alpha": [10.0, 1.0]},
            }
        },
        "covariate_tuning": {"enabled": True, "scoring": "roc_auc", "n_splits": 2},
    }
    return cfg | overrides


def test_config_declares_stage17_models_and_five_match_covariates():
    cfg = load_yaml_config(CONFIG)
    by_key = {m["model_key"]: m for m in cfg["models"]}
    assert list(by_key) == [
        "cbramod",
        "labram",
        "reve",
        "luna",
        "steegformer_large",
        "steegformer_largev2",
    ]
    assert cfg["train_modes"] == ["full", "lora"]
    assert cfg["match"] == COVARIATES
    assert cfg["covariates"] == COVARIATES
    assert cfg["n_draws"] == 5 and cfg["control_ratio"] == 2 and cfg["min_group"] == 20
    assert cfg["min_windows_per_child"] == 3 and cfg["units"] == "uV"
    assert cfg["sample_weight"] == "group" and cfg["class_weight"] is None
    # ST-EEGFormer overrides preserve Stage 17 steegformer.yaml settings
    for key in ("steegformer_large", "steegformer_largev2"):
        assert by_key[key]["trainer"]["full"]["max_epochs"] == 15
        assert by_key[key]["trainer"]["full"]["probe_epochs"] == 2
        assert by_key[key]["trainer"]["lora"]["max_epochs"] == 20
        assert by_key[key]["trainer"]["lora"]["validation_fraction"] == 0.2


def test_split_draws_resume_x_extra_matched_folds_and_stage22_outputs(
    tmp_path, monkeypatch, fake_backend
):
    windows, meta = _synthetic_windows(seed=0, short_cell=True)
    monkeypatch.setattr(
        fmc, "load_condition_windows", lambda cfg, plan, metadata=None: (windows, meta)
    )

    fit_calls = []
    orig_run = Experiment.run

    def spy_run(self, X, y, **kwargs):
        if X.ndim == 3:
            model_cfg = next(iter(self.config.models.values()))
            fit_calls.append(
                {
                    "return_estimator": self.config.return_estimator,
                    "checkpoint_dir": model_cfg.checkpoints.output_dir,
                    "has_extra": kwargs.get("X_extra") is not None,
                    "groups": kwargs.get("groups"),
                    "y": np.asarray(y),
                    "child_ids": kwargs["sample_metadata"]["group_id"].to_numpy(),
                    "sample_weight": kwargs.get("sample_weight"),
                }
            )
        return orig_run(self, X, y, **kwargs)

    monkeypatch.setattr(Experiment, "run", spy_run)
    cfg = _test_config(tmp_path, fake_backend)

    # Draw 0 alone: writes .parts/ without prematurely marking _SUCCESS
    root = fmc.run(cfg, draws=[0])
    assert not (root / "_SUCCESS").exists()
    assert not (root / "summary.json").exists()
    # 6 contrast fits x 2 conditions = 12 fine-tunes for draw 0
    assert len(fit_calls) == 12
    assert all(not c["return_estimator"] and c["checkpoint_dir"] is None for c in fit_calls)
    # Fits 1, 3, 4, 5 pass X_extra (8 of 12 fits); fits 2 & 6 do not (4 of 12)
    assert sum(c["has_extra"] for c in fit_calls) == 8
    # Matched-set grouping: each matched set contains both classes (0 and 1)
    for call in fit_calls:
        by_group = pd.Series(call["y"]).groupby(call["groups"]).nunique()
        assert (by_group == 2).all()
        assert call["sample_weight"] is not None

    # Draw 1 finishes the run, resumes draw 0 without refitting, and writes Stage 22 outputs
    root2 = fmc.run(cfg, draws=[1])
    assert root2 == root
    assert len(fit_calls) == 24
    assert (root / "_SUCCESS").is_file()

    # Re-running all draws resumes 100% from .parts/ with zero refits
    fmc.run(cfg)
    assert len(fit_calls) == 24

    used = yaml.safe_load((root / "config_used.yaml").read_text())
    assert used["group_filters"][1] == {"adhd": [1]}

    summary = json.loads((root / "summary.json").read_text())
    draws = pd.read_csv(root / "draws.csv")
    assert {
        "unmedicated_vs_control",
        "medicated_vs_unmedicated",
        "axis",
        "transfer",
        "drug_transfer",
        "matched_on",
        "realised_match_shares",
        "n_children",
        "n_children_two_labels",
        "model_key",
        "train_mode",
    } <= set(summary)
    assert summary["model_key"] == "cbramod" and summary["train_mode"] == "full"
    assert summary["matched_on"] == COVARIATES
    assert len(draws) == 2
    assert {
        "unmedicated_vs_control",
        "medicated_vs_control",
        "medicated_vs_unmedicated",
        "normalisation_index",
        "adhd_index",
        "methylphenidate_on_lisdexamfetamine_axis",
        "lisdexamfetamine_on_methylphenidate_axis",
        "unmedicated_vs_control_controls_matched_on",
        "unmedicated_vs_control_drawn_matched_on",
    } <= set(draws.columns)
    # Short cell forces trailing covariate drop for drawn medicated children
    full, dropped = ",".join(COVARIATES), ",".join(COVARIATES[:-1])
    assert draws["unmedicated_vs_control_controls_matched_on"].tolist() == [full, full]
    assert draws["unmedicated_vs_control_drawn_matched_on"].tolist() == [dropped, dropped]
    assert summary["unmedicated_vs_control"]["realised_match_shares"] == {
        "controls": {full: 1.0},
        "drawn": {dropped: 1.0},
    }
    assert summary["unmedicated_vs_control"]["n_draws"] == 2
    assert np.isfinite(summary["unmedicated_vs_control"]["reference_auc"]["median"])
    assert np.isfinite(summary["axis"]["normalisation_index"]["median"])
    assert np.isfinite(summary["transfer"]["adhd_index"]["median"])


def test_load_condition_windows_drops_two_label_children(tmp_path, monkeypatch, fake_backend):
    def fake_build(args, metadata, condition, target_col=None):
        med = ["0", "0", "1", "0"] if condition == "EO_baseline" else ["1", "0", "1", "0"]
        cat = ["none", "none", "Methylphenidate", "none"]
        if condition == "EC_baseline":
            cat[0] = "Lisdexamfetamine"
        cids = np.repeat(["p0", "p1", "p2", "p3"], 3)
        coords = {
            "subject": cids,
            "session": np.full(len(cids), "01"),
            "patient_group_id": cids,
            "sample_id": np.asarray([f"s{i}" for i in range(len(cids))]),
            "combined_diagnosis": np.repeat(["ADHD", "Control", "ADHD", "Control"], 3),
            "adhd": np.repeat(["1", "0", "1", "0"], 3),
            "psychostimulant": np.repeat(med, 3),
            "psychostimulant_category": np.repeat(cat, 3),
            **{c: np.full(len(cids), "0") for c in COVARIATES},
            "channel": np.asarray(["C3", "C4"]),
        }
        return DataContainer(
            X=np.ones((len(cids), 2, 2000), dtype=np.float32),
            dims=("obs", "channel", "time"),
            coords=coords,
            meta={"sfreq": 200.0},
        )

    monkeypatch.setattr(fmc, "build_dataset", fake_build)
    cfg = _test_config(tmp_path, fake_backend)
    cfg["evals"] = [
        {
            "name": "med_adhd_vs_ctrl",
            "target_col": "combined_diagnosis",
            "group_col": "patient_group_id",
            "positive_class": "1",
            "label_map": {"Control": "0", "ADHD": "1"},
        }
    ]
    plan = fmc.build_plan(fmc.widen_group_filters(cfg))
    windows, meta = fmc.load_condition_windows(cfg, plan)
    assert list(meta.index) == ["p1", "p2", "p3"]
    assert meta.attrs["n_children_two_labels"] == 1
    assert all(set(cw.child_id) == {"p1", "p2", "p3"} for cw in windows.values())
