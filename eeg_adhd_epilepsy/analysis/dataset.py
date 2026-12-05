"""High-level dataset builders for EEG analysis."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from coco_pipe.descriptors import KNOWN_FAMILY_TOKENS, load_descriptor_table
from coco_pipe.descriptors.qc import aggregate_family_qc
from coco_pipe.io import (
    BIDSConfig,
    DataContainer,
    aggregate_recordings,
    embedding_label,
    embedding_path,
    load_data,
    load_embeddings,
    normalize_subject_value,
)
from coco_pipe.io.quality import GROUP_BY_COLUMN, run_qc
from coco_pipe.io.utils import load_participants_tsv
from coco_pipe.utils import resolve_n_jobs

from eeg_adhd_epilepsy.analysis.utils.common import pool_containers_streaming, qc_keys
from eeg_adhd_epilepsy.io.bids import (
    DerivativeStage,
    get_derivative_root,
)
from eeg_adhd_epilepsy.qc.feature_qc import compute_grouped_qc_masks

logger = logging.getLogger(__name__)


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


def write_consolidated_epochs(container: DataContainer, path: Path) -> None:
    """Save the epochs :func:`build_container` loaded, without their ``participants.tsv`` columns.

    :func:`read_consolidated_epochs` attaches those columns from the current file.
    """
    participants = load_participants_tsv(Path(container.meta["source"]))
    columns = {column for row in participants.values() for column in row}
    array = container.to_xarray()
    DataContainer(array.drop_vars(columns & set(array.coords))).save(path)


# Consolidated epochs files store volts.
_VOLT_SCALES = {"V": 1.0, "mV": 1e3, "uV": 1e6, "µV": 1e6}


def read_consolidated_epochs(
    path: Path,
    subjects: Sequence[str] | None = None,
    target_col: str | None = None,
    units: str | None = None,
) -> DataContainer:
    """Load a :func:`write_consolidated_epochs` file, only the rows of ``subjects`` if given.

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

    ``space`` names the space as the analyses do: the model key (``cbramod``), followed by
    ``_pool-attention`` for REVE's attention read-out and ``_align-leace`` for the window
    vectors with subject identity erased. ``desc`` is the epoch variant (``base`` or
    ``baserejected``).
    """
    # Model keys hold underscores (steegformer_large): peel the known suffixes off the end.
    model, parts = space, set()
    for suffix in ("align-leace", "pool-attention"):
        if model.endswith(f"_{suffix}"):
            model, parts = model.removesuffix(f"_{suffix}"), parts | {suffix}
    if "_pool-" in model or "_align-" in model:
        raise ValueError(f"Unknown embedding space suffix in {space!r}.")
    label = embedding_label(
        desc,
        pooling="attention" if "pool-attention" in parts else "mean",
        transform="Leace" if "align-leace" in parts else None,
    )
    return embedding_path(Path(root) / f"coco-pipe-{model}", label, view, task=task).fpath


IDENTITY_COORDS = frozenset(
    {"subject", "session", "run", "task", "condition", "recording_id", "obs_id", "channel"}
)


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
        if column in IDENTITY_COORDS:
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


def rows_matching(columns: Any, filters: dict[str, list[Any]], n_rows: int) -> np.ndarray:
    """Which of ``n_rows`` rows have a listed value in every column of ``filters`` (compared
    as text); ``columns`` maps a column name to its values (container coords, a DataFrame)."""
    member = np.ones(n_rows, dtype=bool)
    for column, values in filters.items():
        member &= np.isin(np.asarray(columns[column]).astype(str), [str(v) for v in values])
    return member


def group_index(
    container: DataContainer, group_filters: list[dict[str, list[Any]]] | None
) -> np.ndarray:
    """Each row's group: the index of the first group filter it meets, -1 for none (all 0
    without group filters)."""
    group = np.full(container.X.shape[0], -1 if group_filters else 0)
    for index, filters in enumerate(group_filters or []):
        member = rows_matching(container.coords, filters, container.X.shape[0])
        group[(group == -1) & member] = index
    return group


def filter_cohort_container(
    container: DataContainer,
    *,
    group_filters: list[dict[str, list[Any]]] | None,
    filter_col: list[str],
    filter_val: list[list[Any]],
    matched: bool = False,
    covariates: list[str] | None = None,
    min_windows_per_child: int | None = None,
) -> DataContainer:
    """Select the configured cohort from a metadata-enriched container: the group and
    stratum filters, then each child's first recording, then (``min_windows_per_child``)
    per child and condition, keeping a child's rows in conditions where it has at least
    that many windows (e.g. a child with 2 EO and 4 EC windows drops EO and keeps EC),
    then (``matched``) the groups matched on ``covariates`` (see
    :func:`match_covariates`)."""
    keep = group_index(container, group_filters) >= 0
    for column, values in zip(filter_col, filter_val):
        if values:
            keep &= np.isin(
                np.asarray(container.coords[column]).astype(str),
                [str(value) for value in values],
            )
    container = keep_first_recording(container.isel(obs=np.flatnonzero(keep)))
    if min_windows_per_child:
        container = drop_children_with_few_windows(container, int(min_windows_per_child))
    return match_groups(container, group_filters, covariates) if matched else container


def drop_children_with_few_windows(container: DataContainer, min_windows: int) -> DataContainer:
    """The rows of the recordings with at least ``min_windows`` rows in their condition
    (after :func:`keep_first_recording`, a recording is a child's in that condition)."""
    keys = pd.Series(np.asarray(container.coords["subject"]).astype(str))
    if "condition" in container.coords:
        keys = keys + "|" + pd.Series(np.asarray(container.coords["condition"]).astype(str))
    counts = keys.map(keys.value_counts()).to_numpy()
    return container.isel(obs=np.flatnonzero(counts >= min_windows))


def metadata_container(container: DataContainer, covariates: list[str]) -> DataContainer:
    """The container's rows with ``covariates`` as their only features.

    The input of the metadata-only model: what the matching covariates explain without any
    EEG, on the rows (recordings and conditions) the EEG analyses use. Numbers are kept as
    they are; a text covariate (sex) becomes indicator columns.
    """
    columns = {}
    for name in covariates:
        values = pd.Series(np.asarray(container.coords[name]))
        numbers = pd.to_numeric(values, errors="coerce")
        if numbers.notna().any():
            columns[name] = numbers
        else:
            columns.update(pd.get_dummies(values.astype(str), prefix=name, drop_first=True))
    features = pd.DataFrame(columns).astype(float)
    return DataContainer(
        X=features.to_numpy(),
        dims=("obs", "feature"),
        coords={
            **{k: v for k, v in container.coords.items() if not k.startswith("feature")},
            "feature": np.asarray(features.columns, dtype=object),
        },
        ids=container.ids,
        meta={},
    )


# Matched on in every cohort; a cohort config adds its clinical ones (``match_covariates``).
MATCH_COVARIATES = ("sex", "age")


def match_covariates(
    group_filters: list[dict[str, list[Any]]] | None, covariates: list[str] | None = None
) -> list[str]:
    """``MATCH_COVARIATES`` and the cohort's ``covariates``, without those its groups are
    defined by: the matching covariates and the metadata-only model's features."""
    defining = {column for filters in group_filters or [] for column in filters}
    names = dict.fromkeys([*MATCH_COVARIATES, *(covariates or [])])
    return [name for name in names if name not in defining]


def match_groups(
    container: DataContainer,
    group_filters: list[dict[str, list[Any]]],
    covariates: list[str] | None = None,
    random_state: int = 0,
    pooled: bool = False,
) -> DataContainer:
    """The cohort's groups matched on ``match_covariates`` (age in whole years), per condition.

    coco-pipe's ``balance`` keeps, in every cell of condition x covariates, a random draw of
    the larger group the size of the smaller one; a child's rows of a condition go together.
    ``pooled``: the container holds both conditions of each child, matched once with the
    child's EO and EC rows as one unit (cells of the covariates only).
    """
    if not group_filters or len(group_filters) < 2:
        raise ValueError("Matching needs a cohort with two groups (group_filters).")
    names = match_covariates(group_filters, covariates)
    coords = {**container.coords, "_group": group_index(container, group_filters)}
    for name in names:
        values = np.asarray(container.coords[name])
        if name == "age":
            values = np.floor(pd.to_numeric(values, errors="coerce"))
            values = pd.Series(values).map(lambda years: f"{years:.0f}").to_numpy()
        # As text: balance bins numeric covariates into quantiles.
        coords[f"_{name}"] = values.astype(str)
    by_condition = [] if pooled else ["condition"]
    matched = container.replace(coords=coords).balance(
        target="_group",
        strategy="undersample",
        covariates=[*by_condition, *(f"_{name}" for name in names)],
        groups=["subject", *by_condition],
        random_state=random_state,
    )
    added = {"_group", *(f"_{name}" for name in names)}
    return matched.replace(
        coords={key: value for key, value in matched.coords.items() if key not in added}
    )


def keep_subject_rows(values: Any, subjects: set[str]) -> np.ndarray:
    """Row positions whose string subject id is in ``subjects``."""
    return np.flatnonzero(np.isin(np.asarray(values).astype(str), list(subjects)))


def restrict_subjects(
    container: DataContainer, subjects: set[str], subject_col: str = "subject"
) -> DataContainer:
    """Container restricted to rows whose ``subject_col`` is in ``subjects``."""
    return container.isel(obs=keep_subject_rows(container.coords[subject_col], subjects))


def children_in_all(
    containers: Sequence[DataContainer], subject_col: str = "subject"
) -> list[DataContainer]:
    """Each container restricted to the children present in all of them."""
    if not containers:
        return []
    common = set.intersection(
        *(set(np.asarray(c.coords[subject_col]).astype(str)) for c in containers)
    )
    return [restrict_subjects(c, common, subject_col) for c in containers]


def _subset_pool_spec(spec: dict[str, Any], keep: np.ndarray) -> dict[str, Any]:
    """Restrict a lightweight ``container_pool_spec`` to observation positions *keep*."""
    dims = spec["dims"]
    obs_axis = dims.index("obs")
    n_obs = spec["n_obs"]
    shape = list(spec["shape"])
    shape[obs_axis] = int(len(keep))
    coords = {
        key: (
            np.asarray(values)[keep]
            if key == "obs" or (key not in dims and np.ndim(values) == 1 and len(values) == n_obs)
            else values
        )
        for key, values in spec["coords"].items()
    }
    return {
        **spec,
        "shape": tuple(shape),
        "n_obs": int(len(keep)),
        "coords": coords,
        "y": np.asarray(spec["y"])[keep] if spec["y"] is not None else None,
        "ids": np.asarray(spec["ids"])[keep] if spec["ids"] is not None else None,
    }


def _obs_coord_shell(spec: dict[str, Any]) -> DataContainer:
    """Zero-payload obs-coords container from a pool spec (for matching without X)."""
    n_obs = spec["n_obs"]
    dims = spec["dims"]
    coords = {
        key: np.asarray(values)
        for key, values in spec["coords"].items()
        if key not in dims and np.ndim(values) == 1 and len(values) == n_obs
    }
    coords["feature"] = np.asarray(["_"], dtype=object)
    return DataContainer(
        X=np.broadcast_to(np.zeros((), dtype=np.int8), (n_obs, 1)),
        dims=("obs", "feature"),
        coords=coords,
        ids=spec["ids"],
        meta={},
    )


def pool_matched_containers_streaming(
    specs: list[dict[str, Any]],
    loaders: list[Callable[[], DataContainer]],
    *,
    group_filters: list[dict[str, list[Any]]],
    covariates: list[str] | None = None,
    subject_col: str = "subject",
    random_state: int = 0,
) -> DataContainer:
    """Stream-pool unmatched condition containers after keeping children in every condition
    and matching once on the pooled set (each child's conditions kept together)."""
    shells = children_in_all([_obs_coord_shell(spec) for spec in specs], subject_col)
    if any(shell.X.shape[0] == 0 for shell in shells):
        raise ValueError("No children appear in all conditions for pooled matching.")
    matched_shell = match_groups(
        DataContainer.concat(shells),
        group_filters,
        covariates,
        random_state=random_state,
        pooled=True,
    )
    matched_subjects = set(np.asarray(matched_shell.coords[subject_col]).astype(str))
    filtered_specs = []
    filtered_loaders = []
    for spec, loader in zip(specs, loaders, strict=True):
        keep = keep_subject_rows(spec["coords"][subject_col], matched_subjects)
        filtered_specs.append(_subset_pool_spec(spec, keep))
        filtered_loaders.append(
            lambda ld=loader, subjects=matched_subjects, col=subject_col: restrict_subjects(
                ld(), subjects, col
            )
        )
    return pool_containers_streaming(filtered_specs, filtered_loaders)


def filter_unit_after_qc(
    container: DataContainer,
    *,
    representation: str,
    min_windows_per_child: int | None,
    matched: bool,
    group_filters: list[dict[str, list[Any]]] | None,
    covariates: list[str] | None,
    conditions: Sequence[str],
    subject_col: str = "subject",
    pooled: bool = False,
) -> tuple[DataContainer, np.ndarray]:
    """Enforce ``min_windows_per_child`` (epoch level) and, when ``matched``, re-match
    after unit quality control. Returns the filtered container and kept row positions."""
    pos = np.arange(container.X.shape[0], dtype=int)
    tagged = container.replace(coords={**container.coords, "_unit_pos": pos})
    if representation == "epoch" and min_windows_per_child:
        tagged = drop_children_with_few_windows(tagged, int(min_windows_per_child))
    if matched:
        if pooled and "condition" in tagged.coords and len(conditions) > 1:
            cond_arr = np.asarray(tagged.coords["condition"]).astype(str)
            subj_arr = np.asarray(tagged.coords[subject_col]).astype(str)
            common = set.intersection(*(set(subj_arr[cond_arr == str(c)]) for c in conditions))
            tagged = restrict_subjects(tagged, common, subject_col)
        if tagged.X.shape[0] == 0:
            raise ValueError("No observations remain after quality control and window filtering.")
        tagged = match_groups(tagged, group_filters, covariates, pooled=pooled)
    kept = np.asarray(tagged.coords["_unit_pos"], dtype=int)
    clean = tagged.replace(coords={k: v for k, v in tagged.coords.items() if k != "_unit_pos"})
    return clean, kept


def matched_draw(
    pool: pd.DataFrame,
    reference: pd.DataFrame,
    rng: np.random.Generator,
    covariates: Sequence[str],
    ratio: int = 1,
) -> pd.Index:
    """Children of ``pool``, ``ratio`` times as many as ``reference`` has in every cell of
    ``covariates`` (columns of both frames).

    Drops the last covariate (and so on) while a cell of the reference has more children
    than the pool has in it. Without covariates it is a random draw of that size. Unlike
    :func:`match_groups`, which matches a cohort's groups once, this draws anew each call.
    """
    if not covariates:
        if len(pool) < len(reference) * ratio:
            raise ValueError("The pool is smaller than the reference.")
        return pd.Index(rng.choice(pool.index, size=len(reference) * ratio, replace=False))
    for k in range(len(covariates), 0, -1):
        cols = list(covariates[:k])
        need = reference.groupby(cols).size() * ratio
        have = pool.groupby(cols).size().reindex(need.index, fill_value=0)
        if (have >= need).all():
            break
    else:
        raise ValueError("The pool is smaller than the reference.")
    chosen = []
    for cell, n in need.items():
        cell = cell if isinstance(cell, tuple) else (cell,)
        members = pool.index[(pool[cols] == pd.Series(cell, index=cols)).all(axis=1)]
        chosen.extend(rng.choice(members, size=n, replace=False))
    return pd.Index(chosen)


def condition_blocks(
    X: np.ndarray, child: np.ndarray, condition: np.ndarray, conditions: Sequence[str]
) -> dict[str, pd.DataFrame]:
    """Per-child mean of ``X`` in each of the two ``conditions`` (each child that has it)
    and the second minus the first, keyed by short name (``EO``, ``EC``, ``EC-EO``)."""
    first, second = (str(c).split("_")[0] for c in conditions)
    frame = pd.DataFrame(np.asarray(X, dtype=float))
    frame["child"], frame["condition"] = np.asarray(child).astype(str), np.asarray(condition)
    means = {
        str(c).split("_")[0]: g.drop(columns="condition").groupby("child").mean()
        for c, g in frame.groupby("condition")
        if c in conditions
    }
    both = means[first].index.intersection(means[second].index)
    return {
        first: means[first],
        second: means[second],
        f"{second}-{first}": means[second].loc[both] - means[first].loc[both],
    }


def cap_windows_per_child(
    container: DataContainer,
    max_windows: dict[str, int] | None,
    subject_col: str = "subject",
    random_state: int = 0,
) -> DataContainer:
    """At most ``max_windows[condition]`` rows per child and condition: a random draw,
    seeded by the child and condition (the same whatever other children the cohort
    holds), in the original order. Conditions without a cap, and ``None``, keep
    every row.

    A few children have far more windows than the median one; uncapped, they would
    shape a fit on windows almost alone.
    """
    return container.subsample(
        max_windows,
        by=(subject_col, "condition"),
        random_state=random_state,
    )


def keep_first_recording(container: DataContainer) -> DataContainer:
    """Each child's recording at the youngest age, per condition, among those the cohort kept.

    A child (``patient_group_id``) recorded twice counts once; one whose first recording has
    no epochs of a condition keeps the other for it.
    """
    if not {"patient_group_id", "age"} <= set(container.coords):
        return container
    rows = pd.DataFrame(
        {
            key: np.asarray(container.coords[key])
            for key in ("patient_group_id", "condition", "subject")
        }
    ).assign(age=pd.to_numeric(np.asarray(container.coords["age"]), errors="coerce"))
    first = rows.sort_values(["age", "subject"]).drop_duplicates(["patient_group_id", "condition"])
    keep = pd.MultiIndex.from_frame(rows[["condition", "subject"]]).isin(
        pd.MultiIndex.from_frame(first[["condition", "subject"]])
    )
    return container.isel(obs=np.flatnonzero(keep))


def build_dataset(
    args,
    meta_df: pd.DataFrame | None,
    condition: str,
    target_col: str | None = None,
    *,
    analysis_mode: str | None = None,
    representation: str | None = None,
) -> DataContainer:
    """Top-level dataset orchestrator.

    ``analysis_mode`` and ``representation`` may be passed explicitly to load a
    layout other than the run's current mode; both default to the matching
    ``args`` attribute.
    """
    if meta_df is None:
        subjects = None
    else:
        mask = pd.Series(True, index=meta_df.index)
        for col, vals in zip(args.filter_col, args.filter_val):
            if col in meta_df.columns:
                mask &= meta_df[col].astype(str).isin(vals)
        subjects = sorted(
            {
                normalize_subject_value(subject)
                for subject in meta_df.loc[mask, args.subject_col].dropna().unique()
            }
        )

    input_mode = args.input_mode
    effective_input_mode = (
        args.reduced_source_input_mode if input_mode == "reduced_dimensions" else input_mode
    )
    analysis_mode = analysis_mode if analysis_mode is not None else args.analysis_mode
    representation = (
        representation if representation is not None else getattr(args, "representation", "")
    )
    if effective_input_mode == "raw":
        epochs_file = consolidated_epochs_path(
            Path(args.bids_root), args.desc, condition, args.task
        )
        # The consolidated file holds volts; read_consolidated_epochs scales it to args.units.
        if args.use_derivatives and epochs_file.exists():
            logger.info(f"Loading saved epochs from {epochs_file}")
            container = read_consolidated_epochs(
                epochs_file, subjects, target_col=target_col, units=args.units
            )
        else:
            container = build_container(
                bids_root=Path(args.bids_root),
                use_derivatives=args.use_derivatives,
                subjects=list(subjects) if subjects is not None else None,
                task=args.task,
                segment_duration=args.segment_duration,
                overlap=args.overlap,
                metadata_df=meta_df,
                subject_col=args.subject_col,
                target_col=target_col,
                desc=args.desc,
                condition=condition,
                units=args.units,
                n_jobs=resolve_n_jobs(args.n_jobs),
            )
    elif effective_input_mode == "descriptors":
        qc_config = args.qc or {}
        column_prune = qc_config.get("column_prune", {})
        container = load_descriptor_table(
            table_path=Path(args.descriptor_table_path),
            known_families=KNOWN_FAMILY_TOKENS,
            condition=condition,
            target_col=target_col,
            subjects=subjects,
            subject_col=args.subject_col,
            descriptor_families=args.descriptor_families,
            descriptor_max_abs_value=args.descriptor_max_abs_value,
            drop_degenerate_columns=bool(column_prune.get("enabled", False)),
            max_missing_rate=float(column_prune.get("max_missing_rate", 0.20)),
            drop_constant_columns=bool(column_prune.get("drop_constant", True)),
            max_row_drop_rate=column_prune.get("max_row_drop_rate"),
            location_statistic=args.location_statistic,
        )
        if meta_df is not None:
            container = attach_subject_metadata(container, meta_df, args.subject_col)
        scoring_container = container
        feature_names = (
            np.asarray(scoring_container.coords.get("feature", []), dtype=object)
            .astype(str)
            .tolist()
        )
        outlier_config = qc_config.get("outlier", {})
        group_by = outlier_config.get("group_by")
        if group_by is not None and group_by not in GROUP_BY_COLUMN:
            choices = ", ".join(repr(choice) for choice in GROUP_BY_COLUMN)
            raise ValueError(f"qc.outlier.group_by must be one of {choices}; got {group_by!r}.")
        if qc_config and group_by is not None:
            family_masks, qc_result = compute_grouped_qc_masks(
                scoring_container, subject_col=args.subject_col, qc_config=qc_config
            )
            ids = qc_keys(scoring_container)
            bad_ids = {family: ids[~mask].tolist() for family, mask in family_masks.items()}
            container.meta = {
                **dict(container.meta),
                "family_qc_bad_ids": bad_ids,
                "family_qc_group_by": group_by,
            }
        else:
            outlier = qc_config.get("outlier", {})
            clean_scoring, qc_result = run_qc(
                scoring_container,
                epoch_z_threshold=float(outlier.get("z_threshold", 5.0)),
                epoch_outlier_fraction_threshold=float(outlier.get("epoch_outlier_fraction", 0.30)),
                subject_z_threshold=float(outlier.get("z_threshold", 5.0)),
                subject_outlier_fraction_threshold=float(
                    outlier.get("subject_outlier_fraction", 0.20)
                ),
                subject_col=args.subject_col,
            )
            qc_result.feature_columns_dropped = container.meta.get("dropped_feature_columns")
            qc_result.family_qc = aggregate_family_qc(
                pd.DataFrame(clean_scoring.X, columns=feature_names),
                feature_names,
                known_families=KNOWN_FAMILY_TOKENS,
                feature_schema=clean_scoring.feature_schema(),
            )
            if clean_scoring.ids is not None and container.ids is not None:
                keep_ids = set(np.asarray(clean_scoring.ids).astype(str))
                keep_indices = np.flatnonzero(
                    np.isin(np.asarray(container.ids).astype(str), list(keep_ids))
                )
                container = container.isel(obs=keep_indices)
        container.meta = {**dict(container.meta), "qc_result": qc_result}
    elif effective_input_mode == "metadata":
        # Complete columns only, so no row is lost to an undefined descriptor.
        container = load_descriptor_table(
            table_path=Path(args.descriptor_table_path),
            known_families=KNOWN_FAMILY_TOKENS,
            condition=condition,
            target_col=target_col,
            subjects=subjects,
            subject_col=args.subject_col,
            location_statistic=args.location_statistic,
            drop_degenerate_columns=True,
            max_missing_rate=0.0,
        )
        if meta_df is not None:
            container = attach_subject_metadata(container, meta_df, args.subject_col)
        container = metadata_container(
            container,
            match_covariates(args.group_filters, getattr(args, "match_covariates", None)),
        )
    elif effective_input_mode == "foundation_embeddings":
        container = load_embeddings(
            foundation_embedding_file(
                Path(args.embedding_derivative_root),
                args.embedding_model_key,
                args.desc,
                task=args.task,
            ),
            representation="recording" if representation == "recording" else "epoch",
            conditions=condition,
            subjects=subjects,
            subject_metadata_df=meta_df,
            subject_key=args.subject_col if meta_df is not None else None,
        )
    else:
        raise ValueError(f"Unsupported input mode '{input_mode}'.")
    container = filter_cohort_container(
        container,
        group_filters=args.group_filters,
        filter_col=args.filter_col,
        filter_val=args.filter_val,
        matched=bool(getattr(args, "matched", False)),
        covariates=getattr(args, "match_covariates", None),
        # window-level fits only: one row per recording needs no minimum
        min_windows_per_child=(
            getattr(args, "min_windows_per_child", None) if representation == "epoch" else None
        ),
    )

    represented = container
    if effective_input_mode == "raw":
        if representation == "recording":
            container = aggregate_recordings(container)
        elif representation != "epoch":
            raise ValueError(
                f"Raw representation must be 'epoch' or 'recording', got '{representation}'."
            )

        if analysis_mode == "flat":
            represented = container.flatten(preserve="obs")
        elif analysis_mode == "sensor":
            represented = container
        else:
            raise ValueError(
                f"Raw inputs support analysis_mode 'flat' or 'sensor', got '{analysis_mode}'."
            )
    represented.meta = dict(represented.meta)
    represented.meta.update(
        {
            "input_mode": input_mode,
            "source_input_mode": effective_input_mode,
            "condition": condition,
            "analysis_mode": analysis_mode,
            "representation": representation,
            "loaded_obs": int(container.X.shape[0]),
            "loaded_subjects": int(
                pd.Index(np.asarray(container.coords.get(args.subject_col, []))).nunique()
            )
            if args.subject_col in container.coords
            else None,
            "samples_used": int(represented.X.shape[0]),
        }
    )
    return represented
