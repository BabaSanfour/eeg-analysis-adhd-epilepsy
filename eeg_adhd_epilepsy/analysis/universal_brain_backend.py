"""Universal Brain Model (Meta FAIR) backend and EEG input adaptation.

Integrates all four released ``facebook/universal-brain-{xtiny,tiny,small,base}``
checkpoints (pinned Hugging Face revisions) with ``coco-pipe``'s foundation model
registry and backend API so both frozen-embedding extraction and end-to-end
(full / LoRA) fine-tuning run through the study's standard pipeline.
"""

from __future__ import annotations

import contextlib
import functools
import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mne
import numpy as np
from coco_pipe.decoding._specs import FoundationModelSpec, SignalMetadata
from coco_pipe.decoding.foundation_models._base import (
    BackendBase,
    check_weights,
    resolve_revision,
    seeded,
)
from coco_pipe.decoding.foundation_models._loader import _BACKEND_MAP, register_backend
from coco_pipe.decoding.registry import ESTIMATOR_SPECS, register_estimator_spec
from coco_pipe.io.utils import bids_recording_id
from mne_bids import BIDSPath, get_entities_from_fname
from sklearn.preprocessing import RobustScaler

from eeg_adhd_epilepsy.preproc.epochs import make_epochs_from_preproc_raw


@dataclass(frozen=True)
class UniversalBrainSizeSpec:
    """Published Universal Brain Model size configuration."""

    size: str
    model_key: str
    hub_repo: str
    revision: str
    embedding_dim: int
    n_layers: int
    n_heads: int


UNIVERSAL_BRAIN_BACKEND = "universal_brain"
UNIVERSAL_BRAIN_PACKAGE_VERSION = "0.1.1"
UNIVERSAL_BRAIN_SFREQ = 200.0
UNIVERSAL_BRAIN_SEGMENT_DURATION = 8.0
UNIVERSAL_BRAIN_PASSBAND: tuple[float, float] = (0.1, 75.0)
UNIVERSAL_BRAIN_NOTCH_FREQS: tuple[float, float] = (50.0, 60.0)
UNIVERSAL_BRAIN_CLAMP = 20.0
UNIVERSAL_BRAIN_MONTAGE = "colin27_1020"
UNIVERSAL_BRAIN_LORA_TARGET_MODULES: tuple[str, ...] = (
    "wq",
    "wk",
    "wv",
    "wo",
    "w1",
    "w2",
    "w3",
)
UNIVERSAL_BRAIN_SIZES: dict[str, UniversalBrainSizeSpec] = {
    "universal_brain_xtiny": UniversalBrainSizeSpec(
        size="xtiny",
        model_key="universal_brain_xtiny",
        hub_repo="facebook/universal-brain-xtiny",
        revision="7efc94d6b562e96b2ac4f0c1746153bc999e8488",
        embedding_dim=128,
        n_layers=6,
        n_heads=2,
    ),
    "universal_brain_tiny": UniversalBrainSizeSpec(
        size="tiny",
        model_key="universal_brain_tiny",
        hub_repo="facebook/universal-brain-tiny",
        revision="ff11aae548ba58e318f041e2aed581ee69f85383",
        embedding_dim=192,
        n_layers=12,
        n_heads=3,
    ),
    "universal_brain_small": UniversalBrainSizeSpec(
        size="small",
        model_key="universal_brain_small",
        hub_repo="facebook/universal-brain-small",
        revision="06466d9424becca14997151837f888865ccfa0f7",
        embedding_dim=384,
        n_layers=12,
        n_heads=6,
    ),
    "universal_brain_base": UniversalBrainSizeSpec(
        size="base",
        model_key="universal_brain_base",
        hub_repo="facebook/universal-brain-base",
        revision="dacd78fe5461a94a094c3fbba84858eff74de3a7",
        embedding_dim=768,
        n_layers=12,
        n_heads=12,
    ),
}
UNIVERSAL_BRAIN_MODEL_KEYS: tuple[str, ...] = tuple(UNIVERSAL_BRAIN_SIZES)
_SIZE_TO_MODEL_KEY: dict[str, str] = {cfg.size: key for key, cfg in UNIVERSAL_BRAIN_SIZES.items()}


def is_universal_brain_model(model_key: str | None) -> bool:
    """Return True when ``model_key`` is one of the registered Universal Brain sizes."""
    return model_key in UNIVERSAL_BRAIN_SIZES


def _resolve_size_spec(size_or_key: str) -> UniversalBrainSizeSpec:
    key = _SIZE_TO_MODEL_KEY.get(size_or_key, size_or_key)
    if key not in UNIVERSAL_BRAIN_SIZES:
        allowed = ", ".join(UNIVERSAL_BRAIN_MODEL_KEYS)
        raise ValueError(
            f"Unknown Universal Brain model {size_or_key!r}; expected one of: {allowed}."
        )
    return UNIVERSAL_BRAIN_SIZES[key]


def ubm_upstream_provenance() -> dict[str, Any]:
    """Explicit upstream preprocessing and montage provenance for UBM runs."""
    return {
        "upstream_reference": "common_average_reference (CAR) applied upstream in preproc/base.py",
        "upstream_line_noise": (
            "ZapLine (60 Hz) + optional spectrum interpolation applied upstream in "
            "preproc/base.py; followed by UBM EegExtractor zero-phase FIR notch [50.0, 60.0] Hz "
            "on continuous signal"
        ),
        "electrode_positions_source": (
            "template colin27_1020 head coordinates transformed to MNI305 metres via MNE "
            "fsaverage-trans.fif (not individually digitized)"
        ),
        "continuous_filtering_before_epoching": True,
        "robust_scaler_span": "whole_continuous_recording",
    }


def validate_ubm_container(
    container: Any,
    *,
    expected_channels: Sequence[str] | None = None,
) -> list[str]:
    """Ensure ``container`` holds continuously pre-adapted UBM data and exact channel order.

    Raises :class:`ValueError` unless ``container.meta['ubm_preprocessed']`` is ``True``
    and, when ``expected_channels`` is given, the container's channel coordinate order
    strictly equals ``expected_channels``.
    """
    meta = getattr(container, "meta", None) or {}
    if meta.get("ubm_preprocessed") is not True:
        raise ValueError(
            "Universal Brain Model requires continuous pre-adapted inputs with "
            "container.meta['ubm_preprocessed'] == True; per-window fallback scaling is disabled."
        )
    coords = getattr(container, "coords", None) or {}
    if "channel" not in coords:
        raise ValueError("Universal Brain container is missing the 'channel' coordinate.")
    ch_names = [str(ch) for ch in coords["channel"]]
    if not ch_names:
        raise ValueError("Universal Brain container has an empty 'channel' coordinate.")
    if expected_channels is not None:
        expected = [str(ch) for ch in expected_channels]
        if ch_names != expected:
            raise ValueError(
                f"Universal Brain channel order mismatch: container has {ch_names}, "
                f"expected exact order {expected}."
            )
    return ch_names


@functools.lru_cache(maxsize=1)
def fsaverage_head_to_mni() -> np.ndarray:
    """Return MNE's 4x4 head-to-MNI305 transform (metres), matching NeuralSet."""
    path = Path(mne.__file__).parent / "data" / "fsaverage" / "fsaverage-trans.fif"
    return np.array(mne.read_trans(path)["trans"], dtype=np.float64)


def compute_mni305_channel_positions(
    ch_names: Sequence[str],
    *,
    montage_name: str = UNIVERSAL_BRAIN_MONTAGE,
) -> np.ndarray:
    """Compute 3D MNI305 electrode coordinates in metres for ``ch_names``.

    Uses the study's template montage (``colin27_1020``, head frame in metres)
    and transforms to MNI305 via MNE's bundled ``fsaverage-trans.fif``, matching
    ``neuralset.extractors.ChannelPositions(coord_frame="mni", normalize=None)``.
    Accepts both legacy (T3/T4/T5/T6) and modern (T7/T8/P7/P8) 10-20 names.
    """
    names = [str(name) for name in ch_names]
    if not names:
        raise ValueError("ch_names must be non-empty.")
    info = mne.create_info(names, sfreq=UNIVERSAL_BRAIN_SFREQ, ch_types="eeg")
    info.set_montage(montage_name, match_case=False, on_missing="raise")
    head_locs = np.array([ch["loc"][:3] for ch in info["chs"]], dtype=np.float64)
    if not np.all(np.isfinite(head_locs)) or np.any(np.all(head_locs == 0.0, axis=1)):
        raise ValueError(f"Missing electrode positions for channels {names}.")
    mni_locs = mne.transforms.apply_trans(fsaverage_head_to_mni(), head_locs)
    return np.asarray(mni_locs, dtype=np.float32)


def preprocess_raw_for_universal_brain(
    raw: mne.io.BaseRaw,
    *,
    apply_highpass: bool = True,
    quantize_float16: bool = False,
) -> mne.io.BaseRaw:
    """Adapt a continuous preprocessed MNE Raw recording to Universal Brain's EEG input.

    Reproduces ``universal-brain-base``'s ``EegExtractor`` settings from ``config.json``:
    - picks all EEG channels (``drop_bads=False``)
    - zero-phase FIR notch filter at 50 and 60 Hz (harmonics strictly below Nyquist)
    - zero-phase FIR band-pass 0.1–75.0 Hz (or low-pass 75.0 Hz if ``apply_highpass=False``)
    - resample to 200.0 Hz when ``sfreq != 200.0``
    - channel-wise ``RobustScaler`` across the continuous recording
    - optional float16 storage round-trip (matches ``store_dtype="float16"`` when True)
    - clamp to ``[-20.0, 20.0]``
    """
    out = raw.copy().pick("eeg", exclude=[])
    out.load_data()

    nyquist = float(out.info["sfreq"]) / 2.0
    notch_freqs: list[float] = []
    for freq in UNIVERSAL_BRAIN_NOTCH_FREQS:
        harmonics = np.arange(freq, min(nyquist, 301.0), freq).tolist()
        notch_freqs.extend(f for f in harmonics if f * 1.0025 + 0.5 < nyquist)
    if notch_freqs:
        out.notch_filter(
            sorted(set(notch_freqs)),
            picks="all",
            phase="zero",
            filter_length="auto",
            verbose="ERROR",
        )

    l_freq = UNIVERSAL_BRAIN_PASSBAND[0] if apply_highpass else None
    h_freq = UNIVERSAL_BRAIN_PASSBAND[1] if UNIVERSAL_BRAIN_PASSBAND[1] < nyquist else None
    if l_freq is not None or h_freq is not None:
        out.filter(
            l_freq=l_freq,
            h_freq=h_freq,
            picks="all",
            method="fir",
            skip_by_annotation=("edge", "bad_acq_skip"),
            verbose="ERROR",
        )

    if abs(float(out.info["sfreq"]) - UNIVERSAL_BRAIN_SFREQ) > 1e-6:
        out.resample(UNIVERSAL_BRAIN_SFREQ, verbose="ERROR")

    scaler = RobustScaler()
    scaled = scaler.fit_transform(out._data.T).T
    if quantize_float16:
        scaled = scaled.astype(np.float16).astype(np.float64)
    np.clip(scaled, -UNIVERSAL_BRAIN_CLAMP, UNIVERSAL_BRAIN_CLAMP, out=scaled)
    out._data = scaled
    return out


def epoch_preprocessed_raw_for_universal_brain(
    preproc: mne.io.BaseRaw,
    raw_path: Path,
    *,
    bad_channels: str,
    desc: str,
    conditions: Sequence[str],
    grid: str = "match_10s",
    window_offset_s: float = 1.0,
    segment_duration: float = UNIVERSAL_BRAIN_SEGMENT_DURATION,
) -> dict[str, Any] | None:
    """Slice 8 s UBM windows from an already-preprocessed continuous Raw object."""
    if desc not in {"base", "baserejected"}:
        raise ValueError(f"desc must be 'base' or 'baserejected', got {desc!r}.")
    if grid not in {"match_10s", "stride_8s"}:
        raise ValueError(f"grid must be 'match_10s' or 'stride_8s', got {grid!r}.")

    sfreq = float(preproc.info["sfreq"])
    reject = desc == "baserejected"
    epoch_len = 10.0 if grid == "match_10s" else float(segment_duration)
    try:
        epochs = make_epochs_from_preproc_raw(
            preproc,
            segment_duration=epoch_len,
            overlap=0.0,
            reject_by_annotation=reject,
        )
    except ValueError:
        return None
    if len(epochs) == 0:
        return None

    # Number epochs before condition filtering, matching coco_pipe's BIDSDataset.
    all_numbers = np.arange(len(epochs), dtype=int)
    wanted = list(conditions)
    present_codes = set(epochs.events[:, 2].tolist())
    kept_names = [
        name
        for name in wanted
        if name in epochs.event_id and epochs.event_id[name] in present_codes
    ]
    if not kept_names:
        return None

    kept_codes = {epochs.event_id[name] for name in kept_names}
    keep_mask = np.isin(epochs.events[:, 2], list(kept_codes))
    if not keep_mask.any():
        return None

    code_to_name = {code: name for name, code in epochs.event_id.items()}
    kept_numbers = all_numbers[keep_mask]
    kept_conditions = np.asarray(
        [code_to_name[int(code)] for code in epochs.events[keep_mask, 2]],
        dtype=object,
    )

    n_samples = round(float(segment_duration) * sfreq)
    start_sample = round(float(window_offset_s) * sfreq) if grid == "match_10s" else 0
    full_data = epochs.get_data(copy=False)[keep_mask]
    stop_sample = start_sample + n_samples
    if stop_sample > full_data.shape[-1]:
        raise ValueError(
            f"Slice [{start_sample}:{stop_sample}] exceeds epoch length {full_data.shape[-1]} "
            f"in {raw_path.name}."
        )
    X = np.ascontiguousarray(full_data[:, :, start_sample:stop_sample], dtype=np.float32)

    entities = get_entities_from_fname(raw_path)
    bids_path = BIDSPath(
        subject=entities["subject"],
        session=entities.get("session"),
        task=entities.get("task"),
        acquisition=entities.get("acquisition"),
        run=entities.get("run"),
    )
    recording_id = bids_recording_id(bids_path)
    n_obs = len(kept_numbers)
    return {
        "X": X,
        "ch_names": list(epochs.ch_names),
        "sfreq": sfreq,
        "obs": np.asarray([f"{recording_id}_epoch-{i:04d}" for i in kept_numbers], dtype=object),
        "epoch": kept_numbers,
        "recording_id": np.full(n_obs, recording_id, dtype=object),
        "source": np.full(n_obs, str(raw_path), dtype=object),
        "bad_channels": np.full(n_obs, bad_channels, dtype=object),
        "subject": np.full(n_obs, str(entities["subject"]), dtype=object),
        "session": np.full(n_obs, str(entities.get("session") or ""), dtype=object),
        "task": np.full(n_obs, str(entities.get("task") or ""), dtype=object),
        "run": np.full(n_obs, str(entities.get("run") or ""), dtype=object),
        "condition": kept_conditions,
    }


def build_ubm_recording_epochs(
    raw_path: Path,
    *,
    desc: str,
    conditions: Sequence[str],
    grid: str = "match_10s",
    window_offset_s: float = 1.0,
    segment_duration: float = UNIVERSAL_BRAIN_SEGMENT_DURATION,
    apply_highpass: bool = True,
    quantize_float16: bool = False,
) -> dict[str, Any] | None:
    """Preprocess one continuous ``desc-base_eeg.fif`` and return its 8 s UBM windows.

    ``grid="match_10s"`` constructs the exact 10 s epochs of ``preproc/epochs.py``
    (preserving 1-to-1 epoch indices, ``obs`` IDs, and ``baserejected`` AutoReject
    rejections across all models) and extracts the central 8 s slice
    ``[window_offset_s, window_offset_s + segment_duration)`` of every kept epoch.
    ``grid="stride_8s"`` cuts non-overlapping ``segment_duration`` windows directly.
    """
    raw_path = Path(raw_path)
    raw = mne.io.read_raw_fif(raw_path, preload=True, verbose="ERROR")
    bad_channels = ",".join(raw.info.get("bads", []))
    preproc = preprocess_raw_for_universal_brain(
        raw,
        apply_highpass=apply_highpass,
        quantize_float16=quantize_float16,
    )
    return epoch_preprocessed_raw_for_universal_brain(
        preproc,
        raw_path,
        bad_channels=bad_channels,
        desc=desc,
        conditions=conditions,
        grid=grid,
        window_offset_s=window_offset_s,
        segment_duration=segment_duration,
    )


def _load_ubm_encoder(
    *,
    size: str,
    hub_repo: str,
    revision: str,
    pretrained: bool,
    seed: int | None,
    checkpoint_path: str | Path | None = None,
) -> Any:
    """Load the pinned Universal Brain EEG encoder (pretrained or random weights)."""
    from neuraltrain.pretrain import (  # noqa: F401
        device_patching,
        device_pos_embedding,
        extractors,
    )
    from neuraltrain.pretrain import (
        encoder as nt_encoder,
    )
    from universal_brain.checkpoints import load_encoder, on_device

    if checkpoint_path is not None:
        if not pretrained:
            loaded = nt_encoder.load_encoder(
                Path(checkpoint_path),
                None,
                load_weights=False,
                random_init_seed=int(seed or 0),
                device="eeg",
            )
            return on_device(loaded, progress=False)
        return load_encoder(Path(checkpoint_path), device="eeg", progress=False)

    if pretrained:
        return load_encoder(size, device="eeg", revision=revision, progress=False)

    hub_ref = f"hf://{hub_repo}@{revision}"
    loaded = nt_encoder.load_encoder(
        hub_ref,
        None,
        load_weights=False,
        random_init_seed=int(seed),
        device="eeg",
    )
    return on_device(loaded, progress=False)


class UniversalBrainBackend(BackendBase):
    """``coco-pipe`` backend for Meta FAIR's Universal Brain Model (EEG device layer)."""

    def __init__(
        self,
        metadata: FoundationModelSpec,
        model: Any,
        n_outputs: int | None,
        device: str,
        train_mode: str,
        task: str,
        *,
        electrode_names: Sequence[str],
        montage_name: str = UNIVERSAL_BRAIN_MONTAGE,
    ) -> None:
        self._metadata = metadata
        self._model = model
        self._n_outputs = n_outputs
        self._device = device
        self._train_mode = train_mode
        self._task = task
        self._electrode_names: tuple[str, ...] = tuple(str(ch) for ch in electrode_names)
        self._montage_name = montage_name
        self.signal_metadata_: SignalMetadata | None = None

    @property
    def electrode_names(self) -> tuple[str, ...]:
        """Exact channel order used to compute MNI305 coordinates."""
        return self._electrode_names

    @classmethod
    def is_available(cls) -> bool:
        return (
            importlib.util.find_spec("universal_brain") is not None
            and importlib.util.find_spec("torch") is not None
        )

    @classmethod
    def load(
        cls,
        model_key: str,
        metadata: FoundationModelSpec,
        n_outputs: int | None,
        device: str,
        train_mode: str,
        task: str = "classification",
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_target_modules: str
        | list[str]
        | tuple[str, ...] = UNIVERSAL_BRAIN_LORA_TARGET_MODULES,
        lora_dropout: float = 0.0,
        pretrained: bool = True,
        seed: int | None = None,
        **kw: Any,
    ) -> UniversalBrainBackend:
        import torch
        import torch.nn as nn

        if not is_universal_brain_model(model_key):
            raise ValueError(
                f"UniversalBrainBackend only supports {UNIVERSAL_BRAIN_MODEL_KEYS}, "
                f"got {model_key!r}."
            )
        size_spec = UNIVERSAL_BRAIN_SIZES[model_key]
        check_weights(pretrained, seed)
        if train_mode not in metadata.supported_train_modes:
            raise ValueError(
                f"{metadata.display_name} supports train_mode in "
                f"{metadata.supported_train_modes}, got {train_mode!r}."
            )

        electrode_names = kw.pop("electrode_names", None)
        if not electrode_names:
            raise ValueError("Universal Brain requires electrode_names for MNI305 positions.")
        pooling = kw.pop("pooling", "mean")
        if pooling != "mean":
            raise ValueError(f"Universal Brain supports pooling='mean', got {pooling!r}.")
        sfreq = float(kw.pop("sfreq", metadata.pretrained_sfreq))
        input_sfreq = kw.pop("input_sfreq", None)
        if input_sfreq is not None and abs(float(input_sfreq) - sfreq) > 1e-6:
            raise ValueError(
                f"Universal Brain expects {sfreq:g} Hz input, got input_sfreq={input_sfreq:g} Hz."
            )
        kw.pop("n_times", None)
        kw.pop("filename", None)
        already_preprocessed = kw.pop("already_preprocessed", False)
        container_meta = kw.pop("container_meta", None)
        if already_preprocessed is not True:
            raise ValueError(
                "Universal Brain backend requires already_preprocessed=True "
                "(continuous pre-adapted inputs with container.meta['ubm_preprocessed'] == True); "
                "per-window fallback scaling is disabled."
            )
        if container_meta is not None and container_meta.get("ubm_preprocessed") is not True:
            raise ValueError(
                "Universal Brain backend requires container.meta['ubm_preprocessed'] == True."
            )
        montage_name = str(kw.pop("montage_name", UNIVERSAL_BRAIN_MONTAGE))
        checkpoint_path = kw.pop("checkpoint_path", None)
        encoder_override = kw.pop("_encoder_override", None)
        revision = str(kw.pop("revision", None) or metadata.checkpoint_revision)

        if encoder_override is None and not cls.is_available():
            raise ImportError(
                "universal-brain and torch must be installed to load Universal Brain Model."
            )

        if encoder_override is None and checkpoint_path is None and metadata.hub_repo is not None:
            revision = resolve_revision(metadata.hub_repo, revision, token=kw.get("token"))

        electrode_list = [str(ch) for ch in electrode_names]
        mni_positions = compute_mni305_channel_positions(electrode_list, montage_name=montage_name)

        class _UniversalBrainModule(nn.Module):
            """Encoder + MNI305 channel positions + optional linear head."""

            def __init__(
                self,
                encoder: nn.Module,
                positions: np.ndarray,
                head: nn.Module | None,
            ) -> None:
                super().__init__()
                self.encoder = encoder
                self.head = head if head is not None else nn.Identity()
                self.register_buffer(
                    "channel_positions",
                    torch.from_numpy(np.asarray(positions, dtype=np.float32)).unsqueeze(0),
                )

            def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
                positions = self.channel_positions.expand(x.shape[0], -1, -1)
                return self.encoder(x, channel_positions=positions)

            def forward_features(self, x: torch.Tensor) -> torch.Tensor:
                return self.forward_tokens(x).mean(dim=1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.head(self.forward_features(x))

        with contextlib.nullcontext() if pretrained else seeded(int(seed)):
            if encoder_override is not None:
                encoder = encoder_override
            else:
                encoder = _load_ubm_encoder(
                    size=size_spec.size,
                    hub_repo=str(metadata.hub_repo),
                    revision=revision,
                    pretrained=pretrained,
                    seed=seed,
                    checkpoint_path=checkpoint_path,
                )

            if train_mode == "frozen":
                for param in encoder.parameters():
                    param.requires_grad = False
                encoder.eval()
            elif train_mode == "full":
                for param in encoder.parameters():
                    param.requires_grad = True
            elif train_mode == "lora":
                from peft import LoraConfig, get_peft_model

                targets = (
                    list(lora_target_modules)
                    if isinstance(lora_target_modules, (list, tuple))
                    else lora_target_modules
                )
                lora_cfg = LoraConfig(
                    r=int(lora_r),
                    lora_alpha=int(lora_alpha),
                    target_modules=targets,
                    lora_dropout=float(lora_dropout),
                    bias="none",
                )
                encoder = get_peft_model(encoder, lora_cfg)

            head = (
                nn.Linear(int(metadata.embedding_dim), int(n_outputs))
                if n_outputs is not None
                else None
            )
            module = _UniversalBrainModule(encoder, mni_positions, head)

        module = module.to(device)
        backend = cls(
            metadata=metadata,
            model=module,
            n_outputs=n_outputs,
            device=device,
            train_mode=train_mode,
            task=task,
            electrode_names=electrode_list,
            montage_name=montage_name,
        )
        backend._input_sfreq = sfreq
        backend._expected_n_chans = len(electrode_list)
        if metadata.hub_repo is not None:
            backend.checkpoint_revisions = {metadata.hub_repo: revision}
        backend.weights_seed = None if pretrained else int(seed)
        return backend

    def _assert_channel_order(self, X: np.ndarray) -> None:
        """Strictly require input channel order to equal ``electrode_names``."""
        meta = self.signal_metadata_
        if meta is None or not meta.ch_names:
            raise ValueError(
                "Universal Brain requires signal_metadata.ch_names to verify channel order "
                "against the MNI305 electrode_names."
            )
        actual = [str(ch) for ch in meta.ch_names]
        expected = list(self._electrode_names)
        if actual != expected:
            raise ValueError(
                f"Universal Brain channel order mismatch: data channels {actual} != "
                f"MNI305 electrode_names {expected}."
            )
        if X.shape[1] != len(expected):
            raise ValueError(
                f"Universal Brain input has {X.shape[1]} channels, expected {len(expected)}."
            )

    def _validate(self, X: np.ndarray) -> None:
        super()._validate(X)
        self._assert_channel_order(X)

    def _native_input(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float32)

    def release_memory(self) -> None:
        super().release_memory()
        if str(self._device).startswith("cuda"):
            import gc

            import torch

            gc.collect()
            torch.cuda.empty_cache()

    def head_module(self) -> Any:
        return self._model.head

    def reset_head(self, n_outputs: int) -> UniversalBrainBackend:
        import torch.nn as nn

        self._model.head = nn.Linear(int(self._metadata.embedding_dim), int(n_outputs)).to(
            self._device
        )
        self._n_outputs = int(n_outputs)
        return self

    def checkpoint_components(self) -> dict[str, Any]:
        return {"model": self._model}

    def parameter_summary(self) -> dict[str, int]:
        """Return exact total and trainable parameter counts (encoder + head)."""
        encoder_total = sum(p.numel() for p in self._model.encoder.parameters())
        encoder_trainable = sum(
            p.numel() for p in self._model.encoder.parameters() if p.requires_grad
        )
        head_total = sum(p.numel() for p in self._model.head.parameters())
        head_trainable = sum(p.numel() for p in self._model.head.parameters() if p.requires_grad)
        return {
            "encoder_total": int(encoder_total),
            "encoder_trainable": int(encoder_trainable),
            "head_total": int(head_total),
            "head_trainable": int(head_trainable),
            "total": int(encoder_total + head_total),
            "trainable": int(encoder_trainable + head_trainable),
        }

    def _set_backbone_eval(self) -> None:
        self._model.encoder.eval()
        self._model.head.train()

    def _get_skorch_module(self):
        import torch.nn as nn

        class _UBMSkorchModule(nn.Module):
            def __init__(self, backend: UniversalBrainBackend, output_dim: int) -> None:
                super().__init__()
                self._backend = backend
                self._output_dim = output_dim
                self.model = backend._model

            def forward(self, X, sample_weight=None):
                return self.model(X)

            def train(self, mode: bool = True):
                super().train(mode)
                if mode and self._backend._train_mode == "frozen":
                    self._backend._set_backbone_eval()
                return self

        return _UBMSkorchModule

    def transform(
        self, X: np.ndarray, *, return_tokens: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        self._validate(X)
        values = self._native_input(X)
        batch_size = self._eval_batch_size()
        embedding_chunks: list[np.ndarray] = []
        token_chunks: list[np.ndarray] = []
        with self._no_grad():
            for start in range(0, len(values), batch_size):
                tensor = self._to_tensor(values[start : start + batch_size])
                tokens = self._model.forward_tokens(tensor)
                pooled = tokens.mean(dim=1)
                embedding_chunks.append(self._from_tensor(pooled))
                if return_tokens:
                    # Encoder returns (batch, channels * time_patches, hidden) in channel-major
                    # order (space before time).
                    unflattened = tokens.unflatten(1, (tensor.shape[1], -1))
                    token_chunks.append(self._from_tensor(unflattened))
        embeddings = np.concatenate(embedding_chunks, axis=0)
        if return_tokens:
            return embeddings, np.concatenate(token_chunks, axis=0)
        return embeddings

    def get_token_output_metadata(self) -> dict[str, object]:
        return {
            "token_source": "encoder_tokens",
            "token_axes": ["window", "channel", "time_patch", "feature"],
            "token_observation_axes": ["channel", "time_patch"],
            "token_feature_axis": "feature",
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._validate(X)
        values = self._native_input(X)
        batch_size = self._eval_batch_size()
        is_regression = getattr(self, "_task", "classification") == "regression"
        chunks: list[np.ndarray] = []
        with self._no_grad():
            for start in range(0, len(values), batch_size):
                tensor = self._to_tensor(values[start : start + batch_size])
                logits = self._model(tensor)
                if is_regression:
                    chunks.append(self._from_tensor(logits).squeeze(-1))
                else:
                    chunks.append(self._from_tensor(logits.argmax(dim=-1)))
        return np.concatenate(chunks, axis=0)

    def configure_peft(self, lora_config: dict) -> UniversalBrainBackend:
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(**lora_config)
        self._model.encoder = get_peft_model(self._model.encoder, cfg)
        self._train_mode = "lora"
        return self

    def get_embedding_info(self) -> FoundationModelSpec:
        return self._metadata


def universal_brain_spec(size: str) -> FoundationModelSpec:
    """Build the ``FoundationModelSpec`` for one Universal Brain Model size."""
    cfg = _resolve_size_spec(size)
    return FoundationModelSpec(
        name=cfg.model_key,
        import_path="eeg_adhd_epilepsy.analysis.universal_brain_backend:UniversalBrainBackend",
        family="foundation",
        task=("classification", "regression"),
        input_kinds=("epoched",),
        supports_calibration=False,
        fit_smoke_required=False,
        feature_selection=("disabled",),
        display_name=f"Universal Brain Model ({cfg.size})",
        hub_repo=cfg.hub_repo,
        checkpoint_revision=cfg.revision,
        embedding_dim=cfg.embedding_dim,
        pretrained_sfreq=UNIVERSAL_BRAIN_SFREQ,
        preferred_backend=UNIVERSAL_BRAIN_BACKEND,
        dependency_extra="torch",
        expects_microvolts=False,
        input_scale=1.0,
        input_normalization="robust",
        input_clip=UNIVERSAL_BRAIN_CLAMP,
        expected_passband=UNIVERSAL_BRAIN_PASSBAND,
        supported_train_modes=("frozen", "full", "lora"),
        paper_url="https://github.com/facebookresearch/universal-brain",
        model_notes=(
            f"Meta FAIR Universal Brain Model ({cfg.size}, {cfg.n_layers} layers, "
            f"{cfg.n_heads} heads, width {cfg.embedding_dim}, EEG device layer). "
            f"Weights CC BY-NC 4.0 pinned at revision {cfg.revision}. "
            "Expects 200 Hz EEG, band-pass 0.1-75 Hz, notch 50/60 Hz, per-channel RobustScaler "
            "clipped at +/-20, 8 s windows (16 patches of 0.5 s), and 3D MNI305 coordinates in "
            "metres."
        ),
    )


def register_universal_brain() -> None:
    """Idempotently register all Universal Brain size specs and backend with ``coco-pipe``."""
    for model_key in UNIVERSAL_BRAIN_MODEL_KEYS:
        if model_key not in ESTIMATOR_SPECS:
            register_estimator_spec(universal_brain_spec(model_key))
    if UNIVERSAL_BRAIN_BACKEND not in _BACKEND_MAP:
        register_backend(UNIVERSAL_BRAIN_BACKEND, UniversalBrainBackend)
