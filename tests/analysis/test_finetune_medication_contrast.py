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


def _synthetic_containers(
    seed: int = 0, *, n_times: int = 16, ubm_preprocessed: bool = False
) -> dict[str, DataContainer]:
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
            x = rng.normal(scale=0.3, size=(3, 2, n_times)).astype(np.float32)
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
        meta = {"sfreq": 200.0, **({"ubm_preprocessed": True} if ubm_preprocessed else {})}
        containers[cond] = DataContainer(
            X=X_base + rng.normal(scale=0.1, size=X_base.shape).astype(np.float32),
            dims=("obs", "channel", "time"),
            coords=coords,
            meta=meta,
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


def test_finetune_medication_contrast_universal_brain(tmp_path, monkeypatch):
    import torch.nn as nn
    from coco_pipe.decoding import get_foundation_model_spec
    from coco_pipe.decoding.foundation_models._loader import _BACKEND_MAP

    from eeg_adhd_epilepsy.analysis import universal_brain_backend as ubm

    cfg = load_yaml_config(COHORT) | load_yaml_config(CONFIG)
    ubm_ref = {
        m["model_key"]: m
        for m in load_yaml_config("configs/analyses/decoding/universal_brain.yaml")["models"]
    }
    by_key = {m["model_key"]: m for m in cfg["models"]}
    assert ubm.UNIVERSAL_BRAIN_BACKEND in _BACKEND_MAP
    for key in ubm.UNIVERSAL_BRAIN_MODEL_KEYS:
        assert get_foundation_model_spec(key).name == key
        assert by_key[key]["units"] == "V"
        assert {k: v for k, v in by_key[key].items() if k != "units"} == ubm_ref[key]

    class _TinyUBMEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wq = nn.Linear(100, 128, bias=False)
            self.wk = nn.Linear(100, 128, bias=False)
            self.wv = nn.Linear(100, 128, bias=False)
            self.wo = nn.Linear(128, 128, bias=False)
            self.w1 = nn.Linear(128, 128, bias=False)
            self.w2 = nn.Linear(128, 128, bias=False)
            self.w3 = nn.Linear(128, 128, bias=False)

        def forward(self, x, channel_positions):
            b, c, t = x.shape
            h = x[:, :, : (t // 100) * 100].reshape(b, c * (t // 100), 100)
            h = self.wo(self.wq(h) + self.wk(h) + self.wv(h))
            return h + 0.01 * self.w2(self.w1(h) * self.w3(h))

    seen_args = []
    bad = _synthetic_containers(n_times=200, ubm_preprocessed=False)
    monkeypatch.setattr(
        fmc, "build_dataset", lambda args, meta, cond, **kw: (seen_args.append(args), bad[cond])[1]
    )
    trainer = {
        "max_epochs": 1,
        "batch_size": 16,
        "precision": "fp32",
        "validation_fraction": 0.2,
        "early_stopping_patience": 1,
        "lr": 1e-2,
    }
    ubm_model = {
        **by_key["universal_brain_xtiny"],
        "segment_duration": 1.0,
        "device": "cpu",
        "trainer": {"full": {}, "lora": trainer},
    }
    ubm_cfg = {
        **cfg,
        "models": [ubm_model],
        "train_modes": ["lora"],
        "bids_root": str(tmp_path),
        "derivative_root": str(tmp_path / "decoding"),
        "ubm_epochs_root": str(tmp_path / "ubm"),
        "min_group": 10,
        "n_draws": 1,
        "cv": {"n_splits": 3},
        "device": "cpu",
        "verbose": False,
    }
    ubm_cfg["covariate_model"]["logreg"]["grid"] = {"alpha": [10.0, 1.0]}
    ubm_cfg["covariate_tuning"]["n_splits"] = 2

    with pytest.raises(ValueError, match="ubm_preprocessed"):
        fmc.run(ubm_cfg)
    assert seen_args[-1].units == "V" and seen_args[-1].ubm_epochs_root == str(tmp_path / "ubm")

    # Non-UBM models never receive ubm_epochs_root even when set in config.
    seen_args.clear()
    non_ubm = fmc.widen_group_filters(
        {**ubm_cfg, "models": [{**by_key["cbramod"], "segment_duration": 1.0}]}
    )
    fmc.load_condition_windows(non_ubm, fmc._extend_plan(non_ubm))
    assert all(a.units == "uV" and a.ubm_epochs_root is None for a in seen_args)

    good = _synthetic_containers(n_times=200, ubm_preprocessed=True)
    monkeypatch.setattr(fmc, "build_dataset", lambda args, meta, cond, **kw: good[cond])
    monkeypatch.setattr(ubm.UniversalBrainBackend, "is_available", classmethod(lambda cls: True))
    monkeypatch.setattr(ubm, "resolve_revision", lambda repo, rev, **kw: rev)
    monkeypatch.setattr(ubm, "_load_ubm_encoder", lambda **kw: _TinyUBMEncoder())
    root = fmc.run(ubm_cfg)
    assert (root / "_SUCCESS").is_file()
    summary = json.loads((root / "summary.json").read_text())
    assert summary["model_key"] == "universal_brain_xtiny" and summary["train_mode"] == "lora"
    assert np.isfinite(summary["unmedicated_vs_control"]["reference_auc"]["median"])
    assert np.isfinite(summary["axis"]["normalisation_index"]["median"])
