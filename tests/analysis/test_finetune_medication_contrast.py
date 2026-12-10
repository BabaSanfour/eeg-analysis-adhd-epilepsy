"""Public-behaviour test for fine-tuned EEG foundation-model medication contrasts."""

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

COHORT = "configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects/total.yaml"
CONFIG = "configs/analyses/decoding/finetune_medication_contrast.yaml"
COVARIATES = ["epilepsy", "asm_resistant", "autism", "age_group", "sex"]


class _FakeBackend(BackendBase):
    """Minimal backend exercising FoundationClassifier + X_extra without checkpoints."""

    def __init__(self, metadata, model, n_outputs, device, train_mode):
        self._metadata, self._model, self._n_outputs = metadata, model, n_outputs
        self._device, self._train_mode, self._task = device, train_mode, "classification"
        self.signal_metadata_ = None

    is_available = classmethod(lambda cls: True)
    reset_head = lambda self, n_outputs: self  # noqa: E731
    get_embedding_info = lambda self: self._metadata  # noqa: E731
    checkpoint_components = lambda self: {"model": self._model}  # noqa: E731
    transform = lambda self, X: np.asarray(X, dtype=np.float32).mean(axis=-1)  # noqa: E731
    predict = lambda self, X: np.asarray(self._net_.predict(X))  # noqa: E731

    @classmethod
    def load(cls, model_key, metadata, n_outputs, device, train_mode, **kw):
        import torch
        import torch.nn as nn

        torch.manual_seed(0)
        fc = nn.Linear(len(kw.get("electrode_names") or ["C3", "C4"]), n_outputs or 2)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = fc

            def forward(self, X, sample_weight=None):
                return self.fc(X.mean(dim=-1))

        return cls(metadata, Net().to(device), n_outputs, device, train_mode)

    def _get_skorch_module(self):
        return lambda backend, output_dim: backend._model


def _synthetic_containers(seed: int = 0) -> dict[str, DataContainer]:
    rng = np.random.default_rng(seed)
    rows, sigs = [], []
    groups = [("control", 60, 0.0), ("unmedicated", 12, 2.0)]
    groups += [("Methylphenidate", 32, 0.5), ("Lisdexamfetamine", 12, 0.5), ("flip", 1, 0.0)]
    for name, count, shift in groups:
        for _ in range(count):
            is_med = name in ("Methylphenidate", "Lisdexamfetamine")
            rows.append(
                {
                    "child": f"c{len(rows):03d}",
                    "combined_diagnosis": "Control" if name == "control" else "ADHD",
                    "adhd": "0" if name == "control" else "1",
                    "psychostimulant": "1" if is_med else "0",
                    "psychostimulant_category": "unmedicated" if name == "flip" else name,
                    "epilepsy": str(rng.integers(2)),
                    "asm_resistant": "0",
                    "autism": "0",
                    "age_group": rng.choice(["5-8", "9-12"]),
                    "sex": rng.choice(["M", "F"]),
                    "_flip": name == "flip",
                }
            )
            x = rng.normal(scale=0.3, size=(3, 2, 16)).astype(np.float32)
            x[:, 0, :] += shift
            sigs.append(x)
    df = pd.DataFrame(rows)
    short = (df.psychostimulant == "1") & (df.epilepsy == "1") & (df.age_group == "9-12")
    df.loc[short, "sex"] = "M"
    X_base = np.concatenate(sigs, axis=0)

    cols = (
        "combined_diagnosis",
        "adhd",
        "psychostimulant",
        "psychostimulant_category",
        *COVARIATES,
    )
    containers = {}
    for cond in ("EO_baseline", "EC_baseline"):
        c_df = df.copy()
        if cond == "EC_baseline":
            c_df.loc[c_df["_flip"], ["psychostimulant", "psychostimulant_category"]] = [
                "1",
                "Lisdexamfetamine",
            ]
        rep = c_df.loc[c_df.index.repeat(3)].reset_index(drop=True)
        cids = rep["child"].to_numpy()
        coords = {
            "subject": cids,
            "session": np.full(len(rep), "01"),
            "patient_group_id": cids,
            "sample_id": np.asarray([f"{cond}_{i}" for i in range(len(rep))]),
            "channel": np.asarray(["C3", "C4"]),
            **{col: rep[col].to_numpy() for col in cols},
        }
        containers[cond] = DataContainer(
            X=X_base + rng.normal(scale=0.1, size=X_base.shape).astype(np.float32),
            dims=("obs", "channel", "time"),
            coords=coords,
            meta={"sfreq": 200.0},
        )
    return containers


def test_finetune_medication_contrast_end_to_end(tmp_path, monkeypatch):
    register_backend("fake_fmc", _FakeBackend, overwrite=True)
    try:
        containers = _synthetic_containers()
        monkeypatch.setattr(fmc, "build_dataset", lambda args, meta, cond, **kw: containers[cond])
        calls, orig_run, fail_next = [], Experiment.run, [False]

        def spy(self, X, y, **kw):
            if X.ndim == 3:
                if fail_next[0]:
                    raise RuntimeError("cuda oom")
                m = next(iter(self.config.models.values()))
                paired = pd.Series(np.asarray(y)).groupby(kw["groups"]).nunique().eq(2).all()
                calls.append(
                    (
                        self.config.return_estimator,
                        m.checkpoints.output_dir,
                        kw.get("X_extra") is not None,
                        paired,
                    )
                )
            return orig_run(self, X, y, **kw)

        monkeypatch.setattr(Experiment, "run", spy)
        cfg = load_yaml_config(COHORT) | load_yaml_config(CONFIG)
        trainer = {
            "max_epochs": 2,
            "batch_size": 16,
            "precision": "fp32",
            "validation_fraction": 0.2,
            "early_stopping_patience": 2,
            "lr": 1e-2,
        }
        model = {
            **cfg["models"][0],
            "backend": "fake_fmc",
            "segment_duration": 0.08,
            "device": "cpu",
            "trainer": {"full": trainer, "lora": {}},
        }
        cfg |= {
            "models": [model],
            "train_modes": ["full"],
            "bids_root": str(tmp_path),
            "derivative_root": str(tmp_path / "decoding"),
            "min_group": 10,
            "n_draws": 2,
            "cv": {"n_splits": 3},
            "device": "cpu",
            "verbose": False,
        }
        cfg["covariate_model"]["logreg"]["grid"] = {"alpha": [10.0, 1.0]}
        cfg["covariate_tuning"]["n_splits"] = 2

        root = fmc.run(cfg, draws=[0])
        assert not (root / "_SUCCESS").exists() and len(calls) == 14
        assert all(not r and ck is None and paired for r, ck, _, paired in calls)
        assert sum(extra for _, _, extra, _ in calls) == 8

        assert fmc.run(cfg, draws=[1]) == root and (root / "_SUCCESS").is_file()
        fmc.run(cfg)
        assert len(calls) == 28  # resumed without refitting

        used = yaml.safe_load((root / "config_used.yaml").read_text())
        assert used["group_filters"][1] == {"adhd": [1]}
        summary = json.loads((root / "summary.json").read_text())
        draws = pd.read_csv(root / "draws.csv")
        full, dropped = ",".join(COVARIATES), ",".join(COVARIATES[:-1])
        assert summary["model_key"] == "cbramod" and summary["train_mode"] == "full"
        assert summary["n_children_two_labels"] == 1
        assert summary["matched_on"] == COVARIATES and len(draws) == 2
        assert summary["unmedicated_vs_control"]["realised_match_shares"] == {
            "controls": {full: 1.0},
            "drawn": {dropped: 1.0},
        }
        assert np.isfinite(summary["unmedicated_vs_control"]["reference_auc"]["median"])
        assert np.isfinite(summary["axis"]["normalisation_index"]["median"])
        assert np.isfinite(summary["transfer"]["adhd_index"]["median"])
        assert "methylphenidate_on_lisdexamfetamine_axis_index" in summary["drug_transfer"]
        assert "auc_median" in summary["medicated_vs_unmedicated"]

        fail_next[0] = True
        fail_cfg = {**cfg, "derivative_root": str(tmp_path / "fail")}
        with pytest.raises(fmc.FineTuneFitError, match="cuda oom") as exc_info:
            fmc.run(fail_cfg, draws=[0])
        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert not list((tmp_path / "fail").rglob("_SUCCESS"))
        assert not list((tmp_path / "fail").rglob("*.parquet"))
    finally:
        unregister_backend("fake_fmc")
