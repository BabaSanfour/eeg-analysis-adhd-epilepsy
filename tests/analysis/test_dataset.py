import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from coco_pipe.io import DataContainer

from eeg_adhd_epilepsy.analysis import consolidate_epochs
from eeg_adhd_epilepsy.analysis.dataset import (
    attach_subject_metadata,
    build_container,
    build_dataset,
    cap_windows_per_child,
    children_in_all,
    filter_cohort_container,
    foundation_embedding_file,
    match_groups,
    metadata_container,
)
from eeg_adhd_epilepsy.analysis.utils.decoding import build_loader_args
from eeg_adhd_epilepsy.io.bids import write_preproc_dataset_description
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config


def _embedding_container(subjects):
    n = len(subjects)
    return DataContainer(
        X=np.random.default_rng(0).normal(size=(n, 2)),
        dims=("obs", "feature"),
        coords={
            "feature": np.asarray(["embedding_0000", "embedding_0001"], dtype=object),
            "subject": np.asarray(subjects, dtype=object),
            "condition": np.asarray(["EO_baseline"] * n, dtype=object),
        },
        ids=np.asarray([f"rec-{i}" for i in range(n)], dtype=object),
        meta={},
    )


def test_attach_subject_metadata_joins_eval_columns():
    # Foundation embeddings arrive without the eval target/group columns; the join
    # must add them by subject so the supervised separation evals can resolve.
    container = _embedding_container(["0001", "0001", "0002"])
    meta = pd.DataFrame(
        {
            "study_id": [1, 2],
            "combined_diagnosis": ["ADHD", "Control"],
            "patient_group_id": ["g1", "g2"],
        }
    )
    out = attach_subject_metadata(container, meta, "study_id")
    assert list(out.coords["combined_diagnosis"]) == ["ADHD", "ADHD", "Control"]
    assert list(out.coords["patient_group_id"]) == ["g1", "g1", "g2"]
    # existing identity coords are not clobbered
    assert list(out.coords["subject"]) == ["0001", "0001", "0002"]


def test_attach_subject_metadata_replaces_a_stale_copy():
    # A descriptor table or epochs file keeps the metadata of when it was written;
    # the current metadata's (renumbered) group ids must win.
    container = _embedding_container(["0001", "0002"])
    container = container.replace(
        coords={**container.coords, "patient_group_id": np.asarray(["old1", "old2"])}
    )
    meta = pd.DataFrame({"study_id": [1, 2], "patient_group_id": ["g1", "g2"]})
    out = attach_subject_metadata(container, meta, "study_id")
    assert list(out.coords["patient_group_id"]) == ["g1", "g2"]


def test_attach_subject_metadata_missing_subject_is_nan():
    container = _embedding_container(["9999"])
    meta = pd.DataFrame({"study_id": [1], "combined_diagnosis": ["ADHD"]})
    out = attach_subject_metadata(container, meta, "study_id")
    assert pd.isna(out.coords["combined_diagnosis"][0])  # evals treat NaN as missing


def test_filter_cohort_container_applies_group_union_and_column_filter():
    container = _embedding_container(["0001", "0002", "0003", "0004"])
    container = container.replace(
        coords={
            **container.coords,
            "diagnosis": np.asarray(["ADHD", "Control", "ADHD", "Control"]),
            "medicated": np.asarray(["yes", "no", "no", "yes"]),
            "age_group": np.asarray(["5-8", "5-8", "9-12", "13-18"]),
        }
    )

    selected = filter_cohort_container(
        container,
        group_filters=[
            {"diagnosis": ["ADHD"], "medicated": ["yes"]},
            {"diagnosis": ["Control"], "medicated": ["yes"]},
        ],
        filter_col=["age_group"],
        filter_val=[["5-8", "13-18"]],
    )

    assert selected.ids.tolist() == ["rec-0", "rec-3"]


def test_filter_cohort_container_keeps_each_childs_first_recording_per_condition():
    # Child g1 has two recordings, 0001 (age 8) and 0002; 0001 has no EC epochs,
    # so EC falls back to 0002. Child g2 has one recording.
    container = _embedding_container(["0001", "0001", "0002", "0002", "0003", "0003"])
    container = container.replace(
        coords={
            **container.coords,
            "condition": np.asarray(
                ["EO_baseline"] * 3 + ["EC_baseline", "EO_baseline", "EC_baseline"]
            ),
            "patient_group_id": np.asarray(["g1", "g1", "g1", "g1", "g2", "g2"], dtype=object),
            "age": np.asarray([8.0, 8.0, 10.5, 10.5, 12.0, 12.0], dtype=object),
        }
    )

    selected = filter_cohort_container(container, group_filters=None, filter_col=[], filter_val=[])

    assert selected.ids.tolist() == ["rec-0", "rec-1", "rec-3", "rec-4", "rec-5"]


def test_filter_cohort_container_matched_keeps_equal_groups_per_cell():
    # Controls: 3 boys aged 8, 1 girl aged 9; ADHD: 1 boy aged 8, 2 girls aged 9, 1 girl
    # aged 10 (no control to match). Each child has two epochs.
    subjects = [f"{i:04d}" for i in range(8)]
    adhd = [0, 0, 0, 0, 1, 1, 1, 1]
    sex = ["M", "M", "M", "F", "M", "F", "F", "F"]
    age = [8.2, 8.5, 8.9, 9.1, 8.4, 9.3, 9.8, 10.2]
    container = _embedding_container([s for s in subjects for _ in range(2)])
    container = container.replace(
        coords={
            **container.coords,
            "patient_group_id": np.repeat(subjects, 2).astype(object),
            "adhd": np.repeat(adhd, 2),
            "sex": np.repeat(sex, 2),
            "age": np.repeat(age, 2),
            "epilepsy": np.zeros(16, dtype=int),
            "autism": np.zeros(16, dtype=int),
        }
    )

    selected = filter_cohort_container(
        container,
        group_filters=[{"adhd": [0]}, {"adhd": [1]}],
        filter_col=[],
        filter_val=[],
        matched=True,
    )

    kept = pd.DataFrame(
        {
            "subject": selected.coords["subject"],
            "adhd": selected.coords["adhd"],
            "sex": selected.coords["sex"],
            "age": np.floor(selected.coords["age"]),
        }
    )
    assert kept.groupby("subject").size().eq(2).all()  # every epoch of a kept child
    children = kept.drop_duplicates("subject")
    cells = children.groupby(["sex", "age", "adhd"]).size().unstack("adhd")
    assert cells.to_dict("index") == {("F", 9.0): {0: 1, 1: 1}, ("M", 8.0): {0: 1, 1: 1}}


def test_match_groups_pooled_matches_children_with_both_conditions():
    # 4 control boys and 2 ADHD boys aged 8 with both EO and EC, plus two single-condition
    # ADHD boys (0006 EO-only, 0007 EC-only) that must be dropped before matching.
    subjects = [f"{i:04d}" for i in range(6)]
    obs_subjects = [s for s in subjects for _ in range(2)] + ["0006", "0007"]
    conditions = ["EO_baseline", "EC_baseline"] * 6 + ["EO_baseline", "EC_baseline"]
    container = _embedding_container(obs_subjects)
    container = container.replace(
        coords={
            **container.coords,
            "condition": np.asarray(conditions, dtype=object),
            "adhd": np.asarray([a for a in [0, 0, 0, 0, 1, 1] for _ in range(2)] + [1, 1]),
            "sex": np.asarray(["M"] * 14, dtype=object),
            "age": np.asarray(
                [x for x in [8.1, 8.3, 8.5, 8.7, 8.2, 8.6] for _ in range(2)] + [8.4, 8.8]
            ),
            "epilepsy": np.zeros(14, dtype=int),
            "autism": np.zeros(14, dtype=int),
        }
    )

    pooled = match_groups(container, [{"adhd": [0]}, {"adhd": [1]}], pooled=True)

    kept = pd.DataFrame({"subject": pooled.coords["subject"], "adhd": pooled.coords["adhd"]})
    assert {"0006", "0007"}.isdisjoint(set(kept["subject"]))
    assert kept.groupby("subject").size().eq(2).all()  # both conditions of a kept child
    assert kept.drop_duplicates("subject")["adhd"].value_counts().to_dict() == {0: 2, 1: 2}
    with pytest.raises(ValueError, match="all conditions"):
        match_groups(container.isel(obs=[12, 13]), [{"adhd": [0]}, {"adhd": [1]}], pooled=True)


def test_children_in_all_intersects_subjects_and_rejects_empty():
    eo, ec = children_in_all(
        [_embedding_container(["a", "a", "b", "c"]), _embedding_container(["b", "c", "c", "d"])]
    )
    assert list(eo.coords["subject"]) == ["b", "c"]
    assert list(ec.coords["subject"]) == ["b", "c", "c"]
    with pytest.raises(ValueError, match="No children"):
        children_in_all([_embedding_container(["a"]), _embedding_container(["b"])])


def test_foundation_embedding_file_reads_model_keys_with_underscores(tmp_path):
    def dataset_and_name(space, desc="base"):
        path = foundation_embedding_file(tmp_path, space, desc)
        return path.relative_to(tmp_path).parts[0], path.name

    large, large_name = dataset_and_name("steegformer_large")
    erased, erased_name = dataset_and_name("steegformer_large_align-leace")
    assert large == erased == "coco-pipe-steegformer_large"
    assert large_name != erased_name and "Leace" in erased_name
    assert dataset_and_name("steegformer_largev2")[0] == "coco-pipe-steegformer_largev2"
    attention = dataset_and_name("reve_pool-attention")
    assert attention[0] == "coco-pipe-reve" and "Attention" in attention[1]
    assert dataset_and_name("cbramod_seed-3") == (
        "coco-pipe-cbramod",
        "task-clinical_desc-baseRandom3_windowembeddings.nc",
    )
    assert dataset_and_name("cbramod_seed-3_align-leace") == (
        "coco-pipe-cbramod",
        "task-clinical_desc-baseRandom3Leace_windowembeddings.nc",
    )
    assert dataset_and_name("steegformer_large_seed-0_align-leace", desc="baserejected") == (
        "coco-pipe-steegformer_large",
        "task-clinical_desc-baserejectedRandom0Leace_windowembeddings.nc",
    )
    assert dataset_and_name("reve_seed-2_pool-attention") == (
        "coco-pipe-reve",
        "task-clinical_desc-baseRandom2Attention_windowembeddings.nc",
    )
    for bad in ("reve_pool-max", "cbramod_seed-abc", "cbramod_seed--1", "_seed-0"):
        with pytest.raises(ValueError, match="Unknown embedding space suffix"):
            foundation_embedding_file(tmp_path, bad, "base")


def test_filter_cohort_container_drops_children_with_few_windows():
    # 0001: 3 EO windows; 0002: 2 EO windows and 4 EC windows
    subjects = ["0001"] * 3 + ["0002"] * 6
    container = _embedding_container(subjects)
    condition = ["EO_baseline"] * 5 + ["EC_baseline"] * 4
    container = container.replace(
        coords={**container.coords, "condition": np.asarray(condition, dtype=object)}
    )
    kept = filter_cohort_container(
        container, group_filters=None, filter_col=[], filter_val=[], min_windows_per_child=3
    )
    rows = pd.DataFrame({"subject": kept.coords["subject"], "condition": kept.coords["condition"]})
    assert rows.value_counts().to_dict() == {
        ("0002", "EC_baseline"): 4,
        ("0001", "EO_baseline"): 3,
    }  # 0002's 2 EO windows go, its EC ones stay


def test_filter_cohort_container_min_windows_before_matching_preserves_balance():
    # Cell (M, 8): Controls have 0001 (4 windows) and 0002 (2 windows, dropped);
    #              ADHD has 0003 (4 windows) and 0004 (4 windows).
    # Cell (F, 9): Controls have 0005 (4 windows) and 0006 (4 windows);
    #              ADHD has 0007 (1 window, dropped) and 0008 (5 windows, younger)
    #              plus a second older recording 0009 for child 0008 (4 windows, dropped
    #              by first-recording selection before min_windows_per_child).
    # If min_windows_per_child ran after matching, cell (M, 8) would match 2 vs 2 and
    # then drop 0002, leaving 1 control vs 2 ADHD (unbalanced).
    specs = [
        ("0001", "c1", 0, "M", 8.2, 4),
        ("0002", "c2", 0, "M", 8.6, 2),
        ("0003", "c3", 1, "M", 8.3, 4),
        ("0004", "c4", 1, "M", 8.7, 4),
        ("0005", "c5", 0, "F", 9.1, 4),
        ("0006", "c6", 0, "F", 9.4, 4),
        ("0007", "c7", 1, "F", 9.2, 1),
        ("0008", "c8", 1, "F", 9.5, 5),
        ("0009", "c8", 1, "F", 11.0, 4),
    ]
    subjects = [s for s, *_rest, n in specs for _ in range(n)]
    container = _embedding_container(subjects)
    container = container.replace(
        coords={
            **container.coords,
            "patient_group_id": np.asarray(
                [pid for _, pid, *_rest, n in specs for _ in range(n)], dtype=object
            ),
            "adhd": np.asarray([adhd for _, _, adhd, *_rest, n in specs for _ in range(n)]),
            "sex": np.asarray(
                [sex for _, _, _, sex, *_rest, n in specs for _ in range(n)], dtype=object
            ),
            "age": np.asarray([age for _, _, _, _, age, n in specs for _ in range(n)]),
        }
    )

    selected = filter_cohort_container(
        container,
        group_filters=[{"adhd": [0]}, {"adhd": [1]}],
        filter_col=[],
        filter_val=[],
        matched=True,
        min_windows_per_child=3,
    )

    kept = pd.DataFrame(
        {
            "subject": selected.coords["subject"],
            "patient_group_id": selected.coords["patient_group_id"],
            "adhd": selected.coords["adhd"],
            "sex": selected.coords["sex"],
            "age": np.floor(selected.coords["age"]),
        }
    )
    assert kept.groupby("subject").size().ge(3).all()
    assert "0002" not in set(kept["subject"])
    assert "0007" not in set(kept["subject"])
    assert "0009" not in set(kept["subject"])
    children = kept.drop_duplicates("patient_group_id")
    cells = children.groupby(["sex", "age", "adhd"]).size().unstack("adhd")
    assert cells.to_dict("index") == {("F", 9.0): {0: 1, 1: 1}, ("M", 8.0): {0: 1, 1: 1}}


def test_build_dataset_applies_min_windows_only_at_epoch_representation(monkeypatch, tmp_path):
    from eeg_adhd_epilepsy.analysis import dataset

    # 0001 has 3 rows, 0002 has 2 rows (epoch) or 1 row each (recording).
    def fake_load_embeddings(_path, *, representation, **_kwargs):
        subjects = (
            ["0001", "0002"] if representation == "recording" else ["0001"] * 3 + ["0002"] * 2
        )
        return _embedding_container(subjects)

    monkeypatch.setattr(dataset, "load_embeddings", fake_load_embeddings)
    base_cfg = {
        "embedding_derivative_root": str(tmp_path),
        "embedding_model_key": "cbramod",
        "min_windows_per_child": 3,
    }
    epoch_args = build_loader_args(
        {**base_cfg, "representation": "epoch"},
        input_mode="foundation_embeddings",
        layout_mode="flat",
    )
    rec_args = build_loader_args(
        {**base_cfg, "representation": "recording"},
        input_mode="foundation_embeddings",
        layout_mode="flat",
    )

    epoch_loaded = build_dataset(epoch_args, None, "EO_baseline")
    rec_loaded = build_dataset(rec_args, None, "EO_baseline")
    assert set(epoch_loaded.coords["subject"]) == {"0001"}
    assert set(rec_loaded.coords["subject"]) == {"0001", "0002"}


def test_cap_windows_per_child_keeps_a_childs_draw_whatever_the_cohort():
    container = _embedding_container(["0001"] * 12 + ["0002"] * 3)
    cap = {"EO_baseline": 5}

    capped = cap_windows_per_child(container, cap)

    subjects = list(np.asarray(capped.coords["subject"]))
    assert subjects.count("0001") == 5 and subjects.count("0002") == 3
    alone = cap_windows_per_child(container.isel(obs=np.arange(12)), cap)
    assert list(np.asarray(alone.ids)) == list(np.asarray(capped.ids))[:5]
    assert cap_windows_per_child(container, {"EC_baseline": 5}).X.shape[0] == 15


def test_build_dataset_scales_consolidated_epochs_without_reading_fifs(bids_root):
    preproc_root = bids_root / "derivatives" / "preproc"
    write_preproc_dataset_description(preproc_root)
    expected = build_container(bids_root, use_derivatives=True, condition="EO_baseline", units="uV")
    consolidate_epochs.run(bids_root, "base", ["EO_baseline"])
    for fif in preproc_root.rglob("*_epo.fif"):
        fif.unlink()

    args = build_loader_args(
        {"bids_root": str(bids_root), "units": "uV", "representation": "epoch"},
        input_mode="raw",
        layout_mode="sensor",
        use_derivatives=True,
    )
    loaded = build_dataset(args, None, "EO_baseline")

    np.testing.assert_allclose(loaded.X, expected.X, rtol=1e-6)
    assert loaded.X.dtype == expected.X.dtype
    assert loaded.meta["units"] == {"eeg": "uV"}
    assert loaded.meta["sfreq"] == expected.meta["sfreq"]
    bad_args = build_loader_args(
        {"bids_root": str(bids_root), "units": "kV", "representation": "epoch"},
        input_mode="raw",
        layout_mode="sensor",
        use_derivatives=True,
    )
    with pytest.raises(ValueError, match="Unknown voltage unit 'kV'"):
        build_dataset(bad_args, None, "EO_baseline")


def test_cohort_configs_include_asm_resistant_iff_epilepsy_bearing():
    cohorts_root = Path(__file__).resolve().parents[2] / "configs" / "cohorts"
    epilepsy_families = {
        "01_all_subjects",
        "03_no_autism",
        "05_no_autism_with_epilepsy_no_asm",
        "06_no_autism_no_asm",
        "07_epilepsy_only",
    }
    epilepsy_free_families = {"02_no_epilepsy", "04_no_comorbidities"}
    n_epilepsy = n_epilepsy_free = 0
    for path in sorted(cohorts_root.rglob("*.yaml")):
        rel = path.relative_to(cohorts_root)
        if rel.parts[0] == "checks":
            continue
        family = rel.parts[-2]
        covariates = load_yaml_config(path).get("match_covariates") or []
        assert "source_dataset" not in covariates, str(rel)
        if family in epilepsy_families:
            assert "asm_resistant" in covariates, str(rel)
            n_epilepsy += 1
        else:
            assert family in epilepsy_free_families, str(rel)
            assert "asm_resistant" not in covariates, str(rel)
            n_epilepsy_free += 1
    assert n_epilepsy == 85
    assert n_epilepsy_free == 24


def test_asm_resistant_reaches_containers_and_stratifies_matching():
    subjects = ["0001", "0002", "0003", "0004", "0005", "0006"]
    meta = pd.DataFrame(
        {
            "subject": subjects,
            "adhd": [0, 0, 0, 1, 1, 1],
            "sex": ["M"] * 6,
            "age": [8.1, 8.2, 8.3, 8.4, 8.5, 8.6],
            "epilepsy": [1] * 6,
            "autism": [0] * 6,
            "asm_resistant": [0, 1, 0, 0, 1, 1],
        }
    )
    attached = attach_subject_metadata(_embedding_container(subjects), meta, "subject")
    assert list(attached.coords["asm_resistant"]) == [0, 1, 0, 0, 1, 1]

    meta_only = metadata_container(attached, ["sex", "age", "epilepsy", "asm_resistant", "autism"])
    features = list(meta_only.coords["feature"])
    assert "asm_resistant" in features
    np.testing.assert_array_equal(
        meta_only.X[:, features.index("asm_resistant")], [0.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    )

    matched = match_groups(
        attached,
        [{"adhd": [0]}, {"adhd": [1]}],
        covariates=["epilepsy", "asm_resistant", "autism"],
    )
    cells = (
        pd.DataFrame(
            {
                "asm_resistant": matched.coords["asm_resistant"],
                "adhd": matched.coords["adhd"],
            }
        )
        .groupby(["asm_resistant", "adhd"])
        .size()
        .unstack("adhd")
    )
    assert cells.to_dict("index") == {0: {0: 1, 1: 1}, 1: {0: 1, 1: 1}}


def test_missing_asm_resistant_in_epilepsy_warns_stays_nan_and_is_excluded_from_matching(caplog):
    subjects = ["0001", "0002", "0003", "0004"]
    meta = pd.DataFrame(
        {
            "subject": subjects,
            "adhd": [0, 1, 0, 1],
            "sex": ["M"] * 4,
            "age": [8.1, 8.2, 8.3, 8.4],
            "epilepsy": [1, 1, 1, 1],
            "autism": [0] * 4,
            "asm_resistant": [0, 0, np.nan, "n/a"],
        }
    )
    attached = attach_subject_metadata(_embedding_container(subjects), meta, "subject")

    with caplog.at_level(logging.WARNING):
        meta_only = metadata_container(
            attached, ["sex", "age", "epilepsy", "asm_resistant", "autism"]
        )
    features = list(meta_only.coords["feature"])
    dre_col = meta_only.X[:, features.index("asm_resistant")]
    assert dre_col[:2].tolist() == [0.0, 0.0]
    assert np.isnan(dre_col[2]) and np.isnan(dre_col[3])
    assert "0003" in caplog.text and "0004" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        matched = match_groups(
            attached,
            [{"adhd": [0]}, {"adhd": [1]}],
            covariates=["epilepsy", "asm_resistant", "autism"],
        )
    assert "0003" in caplog.text and "0004" in caplog.text
    assert set(matched.coords["subject"]) == {"0001", "0002"}
    assert pd.isna(attached.coords["asm_resistant"][2])
