"""Unit tests for Universal Brain Model backend, input adaptation, and pipeline integration."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import mne
import numpy as np
import pytest
import torch
import torch.nn as nn
from coco_pipe.decoding import get_foundation_model_spec
from coco_pipe.decoding._specs import SignalMetadata
from coco_pipe.decoding.foundation_models import (
    FoundationClassifier,
    FoundationEmbeddingExtractor,
)
from coco_pipe.decoding.foundation_models._loader import _BACKEND_MAP
from coco_pipe.io import DataContainer

from eeg_adhd_epilepsy.analysis.dataset import (
    foundation_embedding_file,
    read_ubm_consolidated_epochs,
    ubm_consolidated_epochs_path,
)
from eeg_adhd_epilepsy.analysis.prepare_ubm_epochs import run as prepare_ubm_run
from eeg_adhd_epilepsy.analysis.universal_brain_backend import (
    UNIVERSAL_BRAIN_BACKEND,
    UNIVERSAL_BRAIN_MODEL_KEYS,
    UNIVERSAL_BRAIN_SIZES,
    UniversalBrainBackend,
    build_ubm_recording_epochs,
    compute_mni305_channel_positions,
    preprocess_raw_for_universal_brain,
    register_universal_brain,
    ubm_upstream_provenance,
    validate_ubm_container,
)
from eeg_adhd_epilepsy.analysis.utils.common import pool_containers
from eeg_adhd_epilepsy.analysis.utils.decoding import scientific_config
from eeg_adhd_epilepsy.preproc.epochs import make_epochs_from_preproc_raw
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

CHANNELS_19 = [
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "T3",
    "C3",
    "Cz",
    "C4",
    "T4",
    "T5",
    "P3",
    "Pz",
    "P4",
    "T6",
    "O1",
    "O2",
]


class _FakeTitanBlock(nn.Module):
    """Minimal TitanTransformer-like block with wq/wk/wv/wo/w1/w2/w3 linear layers."""

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.w1 = nn.Linear(dim, dim, bias=False)
        self.w2 = nn.Linear(dim, dim, bias=False)
        self.w3 = nn.Linear(dim, dim, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        attn = self.wo(self.wq(h) + self.wk(h) + self.wv(h))
        ffn = self.w2(torch.nn.functional.silu(self.w1(h)) * self.w3(h))
        return h + 0.01 * (attn + ffn)


class _FakeUniversalBrainEncoder(nn.Module):
    """Deterministic lightweight double of PretrainedEncoder for CPU unit tests."""

    def __init__(self, hidden_dim: int = 768) -> None:
        super().__init__()
        self.patch_proj = nn.Linear(100, 32)
        self.pos_proj = nn.Linear(3, 32)
        self.block = _FakeTitanBlock(32)
        self.out_proj = nn.Linear(32, hidden_dim)
        self.last_positions_shape: tuple[int, ...] | None = None

    def forward(self, x: torch.Tensor, channel_positions: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T), channel_positions: (B, C, 3) -> (B, C * (T // 100), hidden_dim)
        self.last_positions_shape = tuple(channel_positions.shape)
        batch, n_chans, n_times = x.shape
        n_patches = n_times // 100
        patches = x[:, :, : n_patches * 100].reshape(batch, n_chans, n_patches, 100)
        h = self.patch_proj(patches) + self.pos_proj(channel_positions).unsqueeze(2)
        h = h.reshape(batch, n_chans * n_patches, -1)
        h = self.block(h)
        return self.out_proj(h)


def _make_synthetic_preproc_raw(duration_s: float = 90.0, sfreq: float = 200.0) -> mne.io.RawArray:
    rng = np.random.default_rng(7)
    n_times = int(duration_s * sfreq)
    times = np.arange(n_times) / sfreq
    signal = 1e-5 * rng.standard_normal((len(CHANNELS_19), n_times))
    # Inject 50 Hz and 60 Hz tones + high-frequency 85 Hz component
    signal += 2e-5 * np.sin(2 * np.pi * 60.0 * times)
    signal += 1e-5 * np.sin(2 * np.pi * 50.0 * times)
    signal += 2e-5 * np.sin(2 * np.pi * 85.0 * times)
    info = mne.create_info(CHANNELS_19, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(signal, info, verbose="ERROR")
    raw.set_montage("colin27_1020", match_case=False, on_missing="raise")
    raw.set_annotations(
        mne.Annotations(
            onset=[5.0, 45.0, 15.0025],
            duration=[35.0, 35.0, 9.995],
            description=["BLOCK_EO_baseline", "BLOCK_EC_baseline", "BAD_epoch_EO_baseline"],
        )
    )
    return raw


def test_mni305_positions_19_channels_and_aliases():
    pos_legacy = compute_mni305_channel_positions(CHANNELS_19)
    modern = [
        {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}.get(name, name) for name in CHANNELS_19
    ]
    pos_modern = compute_mni305_channel_positions(modern)

    assert pos_legacy.shape == (19, 3)
    assert pos_legacy.dtype == np.float32
    assert np.all(np.isfinite(pos_legacy))
    np.testing.assert_allclose(pos_legacy, pos_modern, atol=1e-7)
    # Metres scale: head radius ~0.08-0.13 m
    norms = np.linalg.norm(pos_legacy, axis=1)
    assert float(norms.min()) > 0.05
    assert float(norms.max()) < 0.16


def test_continuous_ubm_preprocessing_filters_scales_and_clamps():
    raw = _make_synthetic_preproc_raw(duration_s=90.0, sfreq=200.0)
    preproc = preprocess_raw_for_universal_brain(raw)
    data = preproc.get_data()

    assert preproc.info["sfreq"] == 200.0
    assert data.shape == raw.get_data().shape
    assert np.all(np.isfinite(data))
    assert float(np.max(np.abs(data))) <= 20.0 + 1e-6
    # RobustScaler centers medians near 0 and IQRs near 1
    medians = np.median(data, axis=1)
    q75, q25 = np.percentile(data, [75, 25], axis=1)
    assert float(np.max(np.abs(medians))) < 0.1
    assert np.allclose(q75 - q25, 1.0, atol=0.15)


def test_match_10s_ubm_epochs_align_one_to_one_with_preproc_epochs(tmp_path: Path):
    bids_root = tmp_path / "BIDS"
    eeg_dir = bids_root / "derivatives" / "preproc" / "sub-0001" / "ses-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    raw_path = eeg_dir / "sub-0001_ses-01_task-clinical_run-01_desc-base_eeg.fif"
    raw = _make_synthetic_preproc_raw(duration_s=90.0, sfreq=200.0)
    raw.save(raw_path, overwrite=True, verbose="ERROR")
    (bids_root / "participants.tsv").write_text(
        "participant_id\tage\tsex\nsub-0001\t10\tM\n", encoding="utf-8"
    )

    for desc, reject in (("base", False), ("baserejected", True)):
        ref_epochs = make_epochs_from_preproc_raw(
            raw.copy(), segment_duration=10.0, overlap=0.0, reject_by_annotation=reject
        )
        payload = build_ubm_recording_epochs(
            raw_path,
            desc=desc,
            conditions=("EO_baseline", "EC_baseline"),
            grid="match_10s",
        )
        assert payload is not None
        assert payload["X"].shape == (len(ref_epochs), 19, 1600)
        assert payload["epoch"].tolist() == list(range(len(ref_epochs)))
        assert float(np.max(np.abs(payload["X"]))) <= 20.0

    # Consolidated build + read preserves exact RobustScaled values (no volt rescaling)
    out_dir = tmp_path / "ubm_epochs"
    written = prepare_ubm_run(bids_root, out_dir, n_jobs=1)
    assert len(written) == 4
    eo_path = ubm_consolidated_epochs_path(out_dir, "base", "EO_baseline")
    loaded = read_ubm_consolidated_epochs(eo_path, participants_root=bids_root)
    assert loaded.X.shape == (3, 19, 1600)
    assert float(np.max(np.abs(loaded.X))) <= 20.0
    assert str(loaded.coords["sex"][0]) == "M"


def test_registration_extraction_and_finetune_full_and_lora(tmp_path: Path):
    register_universal_brain()
    assert UNIVERSAL_BRAIN_BACKEND in _BACKEND_MAP
    expected_sizes = {
        "universal_brain_xtiny": (
            "xtiny",
            "facebook/universal-brain-xtiny",
            "7efc94d6b562e96b2ac4f0c1746153bc999e8488",
            128,
            6,
            2,
        ),
        "universal_brain_tiny": (
            "tiny",
            "facebook/universal-brain-tiny",
            "ff11aae548ba58e318f041e2aed581ee69f85383",
            192,
            12,
            3,
        ),
        "universal_brain_small": (
            "small",
            "facebook/universal-brain-small",
            "06466d9424becca14997151837f888865ccfa0f7",
            384,
            12,
            6,
        ),
        "universal_brain_base": (
            "base",
            "facebook/universal-brain-base",
            "dacd78fe5461a94a094c3fbba84858eff74de3a7",
            768,
            12,
            12,
        ),
    }
    assert tuple(expected_sizes) == UNIVERSAL_BRAIN_MODEL_KEYS
    for key, (size, hub_repo, revision, dim, n_layers, n_heads) in expected_sizes.items():
        spec = get_foundation_model_spec(key)
        assert spec.hub_repo == hub_repo
        assert spec.checkpoint_revision == revision
        assert spec.embedding_dim == dim
        assert size in spec.display_name
        assert f"{n_layers} layers" in spec.model_notes
        assert f"{n_heads} heads" in spec.model_notes
        emb_file = foundation_embedding_file(tmp_path, key, "base")
        assert emb_file.parent.name == f"coco-pipe-{key}"
        assert emb_file.name == "task-clinical_desc-base_windowembeddings.nc"
        assert foundation_embedding_file(tmp_path, f"{key}_align-leace", "base").name == (
            "task-clinical_desc-baseLeace_windowembeddings.nc"
        )

    rng = np.random.default_rng(0)
    X = rng.standard_normal((16, 19, 1600)).astype(np.float32)
    y = np.array([0, 1] * 8, dtype=int)
    groups = np.repeat(np.arange(8), 2)

    # Frozen embedding extraction via coco-pipe FoundationEmbeddingExtractor
    base_key = "universal_brain_base"
    base_dim = UNIVERSAL_BRAIN_SIZES[base_key].embedding_dim
    fake_encoder = _FakeUniversalBrainEncoder(hidden_dim=base_dim)
    with mock.patch.object(UniversalBrainBackend, "is_available", classmethod(lambda cls: True)):
        extractor = FoundationEmbeddingExtractor(
            base_key,
            device="cpu",
            store_tokens=False,
            batch_size=8,
            backend_kwargs={
                "already_preprocessed": True,
                "_encoder_override": fake_encoder,
            },
        )
        res = extractor.extract(
            X, signal_metadata=SignalMetadata(sfreq=200.0, ch_names=CHANNELS_19)
        )
        assert res.window_embeddings.shape == (16, base_dim)
        assert res.channel_embeddings is not None
        assert res.channel_embeddings.shape == (16, 19, base_dim)
        assert res.patch_embeddings is not None
        assert res.patch_embeddings.shape == (16, 16, base_dim)
        assert res.token_embeddings is None
        assert np.all(np.isfinite(res.window_embeddings))
        assert fake_encoder.last_positions_shape == (8, 19, 3)

        # Full and LoRA fine-tuning via FoundationClassifier with save_checkpoints disabled
        for train_mode in ("full", "lora"):
            clf = FoundationClassifier(
                model_key=base_key,
                backend=UNIVERSAL_BRAIN_BACKEND,
                train_mode=train_mode,
                device="cpu",
                sfreq=200.0,
                ch_names=CHANNELS_19,
                trainer={
                    "max_epochs": 1,
                    "batch_size": 8,
                    "lr": 1e-3,
                    "validation_fraction": 0.25,
                    "early_stopping_patience": 1,
                },
                lora=(
                    {
                        "r": 4,
                        "alpha": 8,
                        "dropout": 0.0,
                        "target_modules": ["wq", "wk", "wv", "wo", "w1", "w2", "w3"],
                    }
                    if train_mode == "lora"
                    else None
                ),
                backend_kwargs={
                    "already_preprocessed": True,
                    "_encoder_override": _FakeUniversalBrainEncoder(hidden_dim=base_dim),
                },
                checkpoints={"output_dir": None},
                class_weight=None,
                random_state=42,
            )
            clf.fit(X, y, groups=groups)
            summary = clf.backend_.parameter_summary()
            assert summary["head_trainable"] == (base_dim * 2 + 2)
            if train_mode == "full":
                assert summary["trainable"] == summary["total"]
            else:
                assert 0 < summary["encoder_trainable"] < summary["encoder_total"]
                assert summary["trainable"] < summary["total"]

            proba = clf.predict_proba(X[:4])
            assert proba.shape == (4, 2)
            assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
            assert clf.checkpoint_path_ is None
            clf.release_memory()
            assert clf.backend_ is None


def test_non_scientific_keys_preserve_hash_portability():
    base = {"dataset_name": "cohort", "model_key": "universal_brain_base"}
    a = {**base, "save_checkpoints": False, "ubm_epochs_root": "/scratch/a/ubm_epochs"}
    b = {**base, "save_checkpoints": True, "ubm_epochs_root": "/scratch/b/ubm_epochs"}
    assert scientific_config(a) == scientific_config(b) == scientific_config(base)


def test_backend_rejects_unknown_model_key():
    register_universal_brain()
    spec = get_foundation_model_spec("universal_brain_base")
    with pytest.raises(ValueError, match="only supports"):
        UniversalBrainBackend.load(
            "other_model",
            spec,
            n_outputs=2,
            device="cpu",
            train_mode="full",
            electrode_names=CHANNELS_19,
            already_preprocessed=True,
        )


def test_ubm_rejects_unpreprocessed_inputs_and_permuted_channel_order():
    register_universal_brain()
    spec = get_foundation_model_spec("universal_brain_base")

    with pytest.raises(ValueError, match="already_preprocessed=True"):
        UniversalBrainBackend.load(
            "universal_brain_base",
            spec,
            n_outputs=2,
            device="cpu",
            train_mode="full",
            electrode_names=CHANNELS_19,
            already_preprocessed=False,
            _encoder_override=_FakeUniversalBrainEncoder(),
        )

    X = np.zeros((2, len(CHANNELS_19), 1600), dtype=np.float32)
    bad_container = DataContainer(
        X=X,
        dims=("obs", "channel", "time"),
        coords={"obs": ["a", "b"], "channel": CHANNELS_19, "time": np.arange(1600) / 200.0},
        meta={"sfreq": 200.0},
    )
    with pytest.raises(ValueError, match="ubm_preprocessed"):
        validate_ubm_container(bad_container)

    good_container = DataContainer(
        X=X,
        dims=("obs", "channel", "time"),
        coords={"obs": ["a", "b"], "channel": CHANNELS_19, "time": np.arange(1600) / 200.0},
        meta={"sfreq": 200.0, "ubm_preprocessed": True},
    )
    assert validate_ubm_container(good_container, expected_channels=CHANNELS_19) == CHANNELS_19
    swapped = [CHANNELS_19[1], CHANNELS_19[0], *CHANNELS_19[2:]]
    with pytest.raises(ValueError, match="channel order mismatch"):
        validate_ubm_container(good_container, expected_channels=swapped)

    # Pooling two UBM containers preserves ubm_preprocessed == True
    c1 = DataContainer(
        X=X[:1],
        dims=("obs", "channel", "time"),
        coords={"obs": ["a"], "channel": CHANNELS_19, "time": np.arange(1600) / 200.0},
        meta={"sfreq": 200.0, "ubm_preprocessed": True},
    )
    c2 = DataContainer(
        X=X[1:],
        dims=("obs", "channel", "time"),
        coords={"obs": ["b"], "channel": CHANNELS_19, "time": np.arange(1600) / 200.0},
        meta={"sfreq": 200.0, "ubm_preprocessed": True},
    )
    pooled = pool_containers([c1, c2])
    assert pooled.meta.get("ubm_preprocessed") is True

    # Backend transform strictly enforces channel order against MNI305 electrode_names
    backend = UniversalBrainBackend.load(
        "universal_brain_base",
        spec,
        n_outputs=None,
        device="cpu",
        train_mode="frozen",
        electrode_names=CHANNELS_19,
        already_preprocessed=True,
        _encoder_override=_FakeUniversalBrainEncoder(),
    )
    backend.signal_metadata_ = SignalMetadata(sfreq=200.0, ch_names=swapped)
    with pytest.raises(ValueError, match="channel order mismatch"):
        backend.transform(X)


def test_ubm_configs_match_foundation_policy_and_provenance():
    repo_root = Path(__file__).resolve().parents[2]
    foundation_cfg = load_yaml_config(repo_root / "configs/analyses/decoding/foundation.yaml")
    ubm_cfg = load_yaml_config(repo_root / "configs/analyses/decoding/universal_brain.yaml")
    extract_cfg = load_yaml_config(repo_root / "configs/foundation_extraction.yaml")

    assert [m["model_key"] for m in ubm_cfg["models"]] == list(UNIVERSAL_BRAIN_MODEL_KEYS)
    first_lora = ubm_cfg["models"][0]["lora"]
    first_trainer = ubm_cfg["models"][0]["trainer"]
    for model_entry in ubm_cfg["models"]:
        assert model_entry["lora"] == first_lora
        assert model_entry["trainer"] == first_trainer
        assert model_entry["segment_duration"] == 8.0

    assert ubm_cfg["training_defaults"] == foundation_cfg["training_defaults"]
    assert ubm_cfg["cv"] == foundation_cfg["cv"]
    assert ubm_cfg["chance_method"] == foundation_cfg["chance_method"]
    assert ubm_cfg["n_permutations"] == 100
    assert ubm_cfg["sample_weight"] == "group"
    assert ubm_cfg["class_weight"] is None
    assert ubm_cfg["run_pooled"] is True
    assert ubm_cfg["n_jobs"] == 1
    assert ubm_cfg["detailed_unit_reports"] == foundation_cfg["detailed_unit_reports"]
    assert ubm_cfg["report_asset_urls"] == foundation_cfg["report_asset_urls"]
    assert "exclude_targets" not in ubm_cfg
    for mode in ("full", "lora"):
        assert "lr_warmup_epochs" not in ubm_cfg["training_defaults"][mode]
        assert "probe_epochs" not in ubm_cfg["training_defaults"][mode]

    for key in UNIVERSAL_BRAIN_MODEL_KEYS:
        assert extract_cfg["models"][key]["random_seeds"] == list(range(10))

    prov = ubm_upstream_provenance()
    assert "CAR" in prov["upstream_reference"]
    assert "ZapLine" in prov["upstream_line_noise"]
    assert "colin27_1020" in prov["electrode_positions_source"]
    assert prov["continuous_filtering_before_epoching"] is True
    assert prov["robust_scaler_span"] == "whole_continuous_recording"
