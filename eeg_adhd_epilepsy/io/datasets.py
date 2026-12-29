"""Pure BIDS, consolidated-epochs, and foundation-embedding dataset I/O."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.decoding import get_foundation_model_spec
from coco_pipe.decoding.foundation_models import normalize_inclusive_endpoint
from coco_pipe.io import (
    BIDSConfig,
    DataContainer,
    NoDataError,
    embedding_label,
    embedding_path,
    load_data,
    normalize_subject_value,
    write_embedding_dataset,
)
from coco_pipe.io.utils import load_participants_tsv

from eeg_adhd_epilepsy.io.bids import DerivativeStage, get_derivative_root

logger = logging.getLogger(__name__)

# Consolidated epochs files store volts.
_VOLT_SCALES = {"V": 1.0, "mV": 1e3, "uV": 1e6, "µV": 1e6}

_IDENTITY_COORDS = frozenset(
    {"subject", "session", "run", "task", "condition", "recording_id", "obs_id", "channel"}
)

# What each epoch variant of the preproc derivative holds. Every job gives
# descriptions.tsv all of them, so it comes out the same whichever job writes it last.
VARIANTS = {
    "base": "Epochs of the preprocessed recordings",
    "baserejected": (
        "Epochs of the preprocessed recordings, without those overlapping a BAD_ annotation"
    ),
}


def build_container(
    bids_root: Path,
    use_derivatives: bool = False,
    subjects: list[str] | None = None,
    task: str = "clinical",
    session: str | list[str] | None = None,
    segment_duration: float = 10.0,
    overlap: float = 0.0,
    metadata_df: pd.DataFrame | None = None,
    subject_col: str = "subject",
    target_col: str | None = None,
    desc: str = "base",
    condition: str | list[str] | None = None,
    units: str = "V",
    n_jobs: int = 1,
) -> DataContainer:
    """Load raw BIDS data or saved epoch derivatives into a DataContainer.

    ``condition`` names one event or several; ``n_jobs`` threads read saved epochs.
    """
    subjects = subjects or []
    if use_derivatives:
        epochs_root = get_derivative_root(bids_root, DerivativeStage.PREPROC)
        logger.info(f"Loading saved epochs from {epochs_root}")
        config = BIDSConfig(
            path=epochs_root,
            task=task,
            session=session,
            description=desc,
            datatype="eeg",
            suffix="epo",
            loading_mode="load_existing",
            subjects=subjects if subjects else None,
            event_id=condition if condition else None,
            target_col=target_col,
            units=units,
            n_jobs=n_jobs,
        )
        return load_data(config=config)

    logger.info(f"Loading data for {len(subjects)} subjects. Task: {task}")
    config = BIDSConfig(
        path=bids_root,
        task=task,
        session=session,
        loading_mode="epochs",
        window_length=segment_duration,
        stride=segment_duration - overlap,
        subjects=subjects if subjects else None,
        datatype="eeg",
        suffix="eeg",
        target_col=target_col,
        units=units,
    )
    container = load_data(config=config)
    logger.info(f"Initial Container Shape: {container.X.shape}, Dims: {container.dims}")
    return container


def consolidated_epochs_path(
    bids_root: Path, desc: str, condition: str, task: str = "clinical"
) -> Path:
    """The file holding one condition's saved epochs of every recording of variant ``desc``."""
    root = get_derivative_root(bids_root, DerivativeStage.PREPROC)
    return root / f"task-{task}_desc-{desc}_cond-{condition}_epo.joblib"


def read_consolidated_epochs(
    path: Path,
    subjects: Sequence[str] | None = None,
    target_col: str | None = None,
    units: str | None = None,
) -> DataContainer:
    """Load a consolidated epochs file, only the rows of ``subjects`` if given.

    The file stores volts; ``units`` scales the data (e.g. ``"uV"`` multiplies by ``1e6``).
    The ``participants.tsv`` columns of the epochs' dataset are attached as they are now.
    """
    unit = units or "V"
    if unit not in _VOLT_SCALES:
        allowed = ", ".join(_VOLT_SCALES)
        raise ValueError(f"Unknown voltage unit {unit!r}; expected one of: {allowed}.")
    scale = _VOLT_SCALES[unit]
    container = DataContainer.load(path)
    if subjects:
        container = container.select(subject=list(subjects))
    array = container.to_xarray()
    if scale != 1.0:
        array = array.copy(data=array.values * scale)
        array.attrs["units"] = {"eeg": units}
    participants = load_participants_tsv(path.parent)
    table = pd.DataFrame(
        [participants.get(normalize_subject_value(s), {}) for s in array["subject"].values]
    )
    array = array.assign_coords({name: ("obs", table[name].to_numpy()) for name in table})
    if target_col is not None:
        array = array.assign_coords(y=("obs", array[target_col].values))
    return DataContainer(array)


def foundation_embedding_file(
    root: Path, space: str, desc: str, *, view: str = "window", task: str = "clinical"
) -> Path:
    """The all-recordings file of one embedding space, in its model's dataset under ``root``.

    ``space`` names the space as the analyses do: the model key (``cbramod``), optionally
    followed by ``_seed-<n>`` for random-weight embeddings, ``_pool-attention`` for REVE's
    attention read-out, and ``_align-leace`` for the window vectors with subject identity
    erased. ``desc`` is the epoch variant (``base`` or ``baserejected``).
    """
    # Model keys hold underscores (steegformer_large): peel the known suffixes off the end.
    model, parts, seed = space, set(), None
    for suffix in ("align-leace", "pool-attention"):
        if model.endswith(f"_{suffix}"):
            model, parts = model.removesuffix(f"_{suffix}"), parts | {suffix}
    if match := re.search(r"_seed-(\d+)$", model):
        model, seed = model[: match.start()], int(match.group(1))
    if not model or "_pool-" in model or "_align-" in model or "_seed-" in model:
        raise ValueError(f"Unknown embedding space suffix in {space!r}.")
    label = embedding_label(
        desc,
        seed=seed,
        pooling="attention" if "pool-attention" in parts else "mean",
        transform="Leace" if "align-leace" in parts else None,
    )
    return embedding_path(Path(root) / f"coco-pipe-{model}", label, view, task=task).fpath


def attach_subject_metadata(
    container: DataContainer,
    meta_df: pd.DataFrame,
    subject_col: str,
) -> DataContainer:
    """Set the container's metadata columns from ``meta_df``, keyed by subject.

    Every ``meta_df`` column (e.g. ``combined_diagnosis``, ``patient_group_id``) is
    written onto the container, replacing the copy a saved table or epochs file
    carries: that copy dates from when the file was written, and surrogate ids such
    as ``patient_group_id`` are renumbered whenever the metadata is rebuilt, so only
    the current metadata joins across sources. Identity coords are kept. Subjects
    with no metadata row get NaN, which the evals already treat as missing. A no-op
    if the container carries no recognizable subject coord.
    """
    subject_key = subject_col if subject_col in container.coords else "subject"
    if subject_key not in container.coords:
        return container

    lookup = meta_df.copy()
    lookup[subject_col] = lookup[subject_col].map(normalize_subject_value)
    lookup = lookup.drop_duplicates(subject_col).set_index(subject_col)

    obs_subjects = pd.Index(
        [normalize_subject_value(value) for value in np.asarray(container.coords[subject_key])]
    )
    new_coords = dict(container.coords)
    for column in lookup.columns:
        if column in _IDENTITY_COORDS:
            continue
        new_coords[column] = np.asarray(
            lookup[column].reindex(obs_subjects).to_numpy(), dtype=object
        )
    return DataContainer(
        X=container.X,
        dims=container.dims,
        coords=new_coords,
        ids=container.ids,
        meta=container.meta,
    )


def write_embedding_dataset_files(root: Path, model_key: str, bids_root: Path) -> None:
    """Write the dataset files of a model's embedding dataset, scratch or project.

    The preproc link is an absolute URI, so it resolves from the scratch copy too,
    whose ``../preproc`` has no ``dataset_description.json``.
    """
    spec = get_foundation_model_spec(model_key)
    preproc_root = get_derivative_root(Path(bids_root), DerivativeStage.PREPROC)
    write_embedding_dataset(
        root,
        VARIANTS,
        name=f"{spec.display_name or model_key} embeddings",
        dataset_links={"preproc": preproc_root.absolute().as_uri()},
    )


def load_recordings(
    config: dict[str, Any],
    model_cfg: dict[str, Any],
    subjects: list[str],
    *,
    n_jobs: int,
) -> DataContainer | None:
    """Every requested condition of ``subjects``, cut at the model's window length.

    None when no recording of theirs has one. A recording that cannot be read
    raises: it is not a recording without epochs (audit C4).
    """
    segment_duration = float(model_cfg["segment_duration"])
    try:
        container = build_container(
            bids_root=Path(config["bids_root"]),
            use_derivatives=True,
            subjects=subjects,
            task=config["task"],
            segment_duration=segment_duration,
            desc=config["desc"],
            condition=list(config["conditions"]),
            units="uV",
            n_jobs=n_jobs,
        )
    except NoDataError:
        return None
    failures = container.meta.get("load_failures") or []
    if failures:
        raise RuntimeError(f"{len(failures)} recording(s) could not be loaded: {failures}")
    container, _ = normalize_inclusive_endpoint(
        container,
        segment_duration=segment_duration,
        expected_sfreq=float(container.meta["sfreq"]),
        on_mismatch="error",
    )
    return container


def parse_weights(tokens: Sequence[str], seeds: Sequence[int]) -> list[int | None]:
    """The weight sets named on the command line: ``pretrained``, seeds, or ``all``."""
    if list(tokens) == ["all"]:
        return [None, *seeds]
    weights: list[int | None] = []
    for token in tokens:
        seed = None if token == "pretrained" else int(token)
        if seed is not None and seed not in seeds:
            raise ValueError(f"Seed {seed} is not in the model's random_seeds {list(seeds)}.")
        if seed in weights:
            raise ValueError(f"Weight set {token!r} is named twice.")
        weights.append(seed)
    return weights
