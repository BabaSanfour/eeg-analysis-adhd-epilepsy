import json

import numpy as np
import pandas as pd
import pytest
import yaml
from coco_pipe.io import DataContainer

from eeg_adhd_epilepsy.analysis import medication_contrast
from eeg_adhd_epilepsy.analysis.dataset import matched_draw
from eeg_adhd_epilepsy.analysis.medication_contrast import (
    _drug_transfer,
    auc,
    build_medication_contrast_grid,
    contrast_scores,
    contrasts,
    covariate_block,
    extract_normalisation_table,
    extract_transfer_table,
    load_medication_contrast_grid,
)
from eeg_adhd_epilepsy.analysis.utils.decoding import build_medication_contrast_plan
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

CONFIG = "configs/analyses/decoding/medication_contrast.yaml"
COVARIATES = ["epilepsy", "asm_resistant", "autism", "age_group", "sex"]


def _config(**overrides):
    config = load_yaml_config(CONFIG) | {
        "conditions": ["EO_baseline", "EC_baseline"],
        "evals": [{"name": "med_adhd_vs_ctrl", "target_col": "diagnosis"}],
        "n_repeats": 1,
    }
    return config | overrides


def _plan(**overrides):
    return build_medication_contrast_plan(_config(**overrides))


def _children(seed=0, drug_shift=(0.3, 0.3)):
    """Controls, unmedicated ADHD shifted far from them, medicated ADHD shifted a little
    (methylphenidate, lisdexamfetamine)."""
    rng = np.random.default_rng(seed)
    groups = [("control", 200, 0.0), ("unmedicated", 40, 1.5)]
    groups += [("Methylphenidate", 110, drug_shift[0]), ("Lisdexamfetamine", 40, drug_shift[1])]
    rows, X = [], []
    for name, n, shift in groups:
        for _ in range(n):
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
            x = rng.normal(size=6)
            x[0] += shift
            X.append(x)
    meta = pd.DataFrame(rows, index=[f"c{i:03d}" for i in range(len(rows))])
    meta.attrs["n_children_two_labels"] = 0
    X = np.array(X)
    blocks = {
        "m_EO": pd.DataFrame(X + rng.normal(scale=0.5, size=X.shape), index=meta.index),
        "m_EC": pd.DataFrame(X + rng.normal(scale=0.5, size=X.shape), index=meta.index),
    }
    return blocks, meta


def test_matched_draw_copies_the_reference_make_up():
    _, meta = _children()
    reference = meta[meta.psychostimulant_category == "unmedicated"]
    pool = meta[meta.psychostimulant == "1"]
    chosen, sets, used = matched_draw(pool, reference, np.random.default_rng(0), COVARIATES)
    assert used == COVARIATES
    assert chosen.is_unique and chosen.isin(pool.index).all()
    assert sets is not None and sets.index.equals(chosen) and sets.isin(reference.index).all()
    pd.testing.assert_series_equal(
        meta.loc[chosen].groupby(COVARIATES).size(),
        reference.groupby(COVARIATES).size(),
    )


def test_run_finds_that_medication_brings_children_towards_controls(tmp_path, monkeypatch):
    blocks, meta = _children()
    monkeypatch.setattr(medication_contrast, "load_children", lambda config, plan: (blocks, meta))
    config = _config(
        n_draws=5,
        dataset_name="pooled_02",
        bids_root=str(tmp_path),
        derivative_root=str(tmp_path / "decoding"),
        group_filters=[
            {"adhd": [0], "psychostimulant": [0]},
            {"adhd": [1], "psychostimulant": [1]},
        ],
    )
    root = medication_contrast.run(config)
    assert (root / "_SUCCESS").is_file()
    summary = json.loads((root / "summary.json").read_text())
    draws = pd.read_csv(root / "draws.csv")
    used = yaml.safe_load((root / "config_used.yaml").read_text())
    assert used["group_filters"][1] == {"adhd": [1]}
    unmedicated = summary["unmedicated_vs_control"]
    assert unmedicated["reference_auc"]["median"] > 0.75 > unmedicated["drawn_auc"]["95"][1]
    assert unmedicated["share_of_draws_reference_higher"] == 1.0
    assert unmedicated["covariates_auc"]["median"] < 0.65
    assert summary["medicated_vs_unmedicated"]["auc_median"] > 0.6
    assert 0.0 < summary["axis"]["normalisation_index"]["median"] < 0.5
    assert summary["transfer"]["adhd_index"]["median"] > 1.0
    assert "methylphenidate_on_lisdexamfetamine_axis_index" in summary["drug_transfer"]
    assert abs(summary["lisdexamfetamine_vs_control"]["difference"]["median"]) < 0.15
    assert len(draws) == 5 and "normalisation_index" in draws


def test_contrasts_skips_small_groups_or_failed_fits():
    blocks, meta = _children()
    small = meta.drop(meta.index[meta.psychostimulant_category == "unmedicated"][5:])
    summary, _ = contrasts(blocks, small, _plan(n_draws=2))
    assert "skipped" in summary["unmedicated_vs_control"] and "skipped" in summary["axis"]
    assert "skipped" in summary["transfer"]
    assert "difference" in summary["lisdexamfetamine_vs_control"]

    nan_blocks = {name: block.assign(nan=np.nan) for name, block in blocks.items()}
    failed, _ = contrasts(nan_blocks, meta, _plan(n_draws=1))
    assert "skipped" in failed["unmedicated_vs_control"] and "skipped" in failed["axis"]


def test_drug_transfer_tells_a_shared_signal_from_a_drug_specific_one():
    def indices(drug_shift):
        blocks, meta = _children(drug_shift=drug_shift)
        drug = meta["psychostimulant_category"]
        ids = {name: meta.index[drug == name] for name in drug.unique()}
        summary, _ = _drug_transfer(
            blocks,
            meta,
            ids["Lisdexamfetamine"],
            ids["Methylphenidate"],
            ids["control"],
            _plan(n_draws=3),
            1,
            ("lisdexamfetamine", "methylphenidate"),
        )
        return summary["methylphenidate_on_lisdexamfetamine_axis_index"]["median"]

    assert indices((1.5, 1.5)) > 0.6
    assert indices((0.0, 1.5)) < 0.3


def test_matched_set_grouping_keeps_medication_covariate_floor_near_chance():
    rows = [
        {"group": g, "epilepsy": ep, "asm_resistant": "0", "autism": au, "age_group": ag, "sex": sx}
        for ep in ("0", "1")
        for au in ("0", "1")
        for ag in ("5-8", "9-12")
        for sx in ("F", "M")
        for g, count in (("ref", 2), ("ctrl", 10))
        for _ in range(count)
    ]
    meta = pd.DataFrame(rows, index=[f"c{i:03d}" for i in range(len(rows))])
    meta.attrs["n_children_two_labels"] = 0
    ref, ctrl = meta[meta.group == "ref"], meta[meta.group == "ctrl"]
    plan = _plan(n_repeats=1, control_ratio=2)
    plan.config["models"]["logreg"]["grid"] = {"alpha": [10.0, 1.0]}
    floor = {"covariates": covariate_block(meta, plan)}

    aucs = []
    for draw in range(6):
        controls, ctrl_sets, _ = matched_draw(
            ctrl, ref, np.random.default_rng(100 + draw), COVARIATES, ratio=2
        )
        y = pd.Series(1, index=ref.index).combine_first(pd.Series(0, index=controls)).astype(int)
        groups = pd.concat([pd.Series(ref.index, index=ref.index), ctrl_sets])
        aucs.append(auc(y, contrast_scores(floor, y, plan, groups=groups)))
    assert abs(float(np.mean(aucs)) - 0.5) < 0.06


def test_realised_covariates_are_recorded_when_a_cell_is_short(tmp_path, monkeypatch):
    blocks, meta = _children()
    short_cell = (meta.psychostimulant == "1") & (meta.epilepsy == "1") & (meta.age_group == "9-12")
    meta.loc[short_cell, "sex"] = "M"
    chosen, _, used = matched_draw(
        meta[meta.psychostimulant == "1"],
        meta[meta.psychostimulant_category == "unmedicated"],
        np.random.default_rng(0),
        COVARIATES,
    )
    assert chosen.is_unique and used == COVARIATES[:-1]

    monkeypatch.setattr(medication_contrast, "load_children", lambda config, plan: (blocks, meta))
    root = medication_contrast.run(
        _config(
            n_draws=2,
            dataset_name="pooled_02",
            bids_root=str(tmp_path),
            derivative_root=str(tmp_path / "decoding"),
            group_filters=[
                {"adhd": [0], "psychostimulant": [0]},
                {"adhd": [1], "psychostimulant": [1]},
            ],
        )
    )
    summary = json.loads((root / "summary.json").read_text())
    draws = pd.read_csv(root / "draws.csv")
    full, dropped = ",".join(COVARIATES), ",".join(COVARIATES[:-1])
    assert summary["matched_on"] == COVARIATES
    assert draws["unmedicated_vs_control_controls_matched_on"].tolist() == [full, full]
    assert draws["unmedicated_vs_control_drawn_matched_on"].tolist() == [dropped, dropped]
    assert summary["unmedicated_vs_control"]["realised_match_shares"] == {
        "controls": {full: 1.0},
        "drawn": {dropped: 1.0},
    }
    assert sum(summary["realised_match_shares"].values()) == pytest.approx(1.0)


def test_descriptors_and_per_source_contrasts_share_draws(tmp_path, monkeypatch):
    def fake_scope(scope_config, condition, _target):
        ids = np.array(["c0", "c1", "c2"])
        coords = {
            "adhd": np.array(["0", "1", "1"]),
            "psychostimulant": np.array(["0", "0", "1"]),
            "psychostimulant_category": np.array(["control", "unmedicated", "Methylphenidate"]),
            **{c: np.array(["0", "0", "0"]) for c in COVARIATES},
            "condition": np.full(3, condition),
        }
        meta_df, y = pd.DataFrame({"group_id": ids}), np.array([0, 1, 1])
        if scope_config["input_mode"] == "foundation_embeddings":
            return (
                DataContainer(X=np.ones((3, 2)), dims=("obs", "feature"), coords=coords, ids=ids),
                meta_df,
                y,
            )
        X = np.array([[1.0, 2.0, np.nan if "EO" in condition else 3.0]] + [[1.0, 2.0, 3.0]] * 2)
        c = DataContainer(
            X=X,
            dims=("obs", "feature"),
            coords={
                **coords,
                "feature": np.array(["a_s1", "a_s2", "b_s1"], dtype=object),
                "feature_measure": np.array(["a", "a", "b"], dtype=object),
            },
            ids=ids,
        )
        bad = {"a": ["EC_baseline|c1"]} if "EC" in condition else {}
        c.meta = {"family_qc_bad_ids": bad, "family_qc_group_by": "measure"}
        return c, meta_df, y

    with monkeypatch.context() as mp:
        mp.setattr(medication_contrast, "load_condition_scope", fake_scope)
        cfg = _config(
            embedding_models=["m"],
            descriptor_table_path="table.parquet",
            exclude_switched_unmedicated=False,
        )
        loaded, loaded_meta = medication_contrast.load_children(
            cfg, build_medication_contrast_plan(cfg)
        )
    assert list(loaded) == ["m_EO", "m_EC", "descriptors_EO", "descriptors_EC"]
    assert list(loaded["descriptors_EO"].columns) == ["a_s1", "a_s2"]
    assert "c1" in loaded["descriptors_EO"].index and "c1" not in loaded["descriptors_EC"].index
    assert set(loaded_meta.index) == {"c0", "c1", "c2"}

    blocks, meta = _children()
    rng = np.random.default_rng(7)
    for cond in ("EO", "EC"):
        blocks[f"m2_{cond}"] = blocks[f"m_{cond}"].iloc[:, :5] + rng.normal(
            scale=0.3, size=(len(meta), 5)
        )
        blocks[f"descriptors_{cond}"] = pd.DataFrame(
            rng.normal(size=(len(meta) - 1, 4)), index=meta.index[1:]
        )
    monkeypatch.setattr(medication_contrast, "load_children", lambda config, plan: (blocks, meta))
    cfg = _config(
        n_draws=2,
        dataset_name="pooled_02",
        bids_root=str(tmp_path),
        derivative_root=str(tmp_path / "decoding"),
        group_filters=[
            {"adhd": [0], "psychostimulant": [0]},
            {"adhd": [1], "psychostimulant": [1]},
        ],
    )
    cfg["models"]["logreg"]["grid"] = {"alpha": [10.0, 1.0]}
    root = medication_contrast.run(cfg)
    summary = json.loads((root / "summary.json").read_text())
    draws = pd.read_csv(root / "draws.csv")
    assert summary["sources"] == ["m", "m2", "descriptors"]
    assert set(summary["by_source"]) == {"m", "m2", "descriptors"}
    assert summary["unmedicated_vs_control"]["reference_auc"]["median"] > 0.75
    assert (
        summary["by_source"]["descriptors"]["unmedicated_vs_control"]["reference_auc"]["median"]
        < 0.7
    )
    assert {
        "descriptors__unmedicated_vs_control",
        "m__unmedicated_vs_control",
        "m2__unmedicated_vs_control",
        "descriptors__normalisation_index",
    } <= set(draws.columns)


def test_load_children_drops_two_label_and_switched_children(tmp_path, monkeypatch):
    def scope(config, condition, target):
        med = ["0", "0", "1", "0"] if condition == "EO_baseline" else ["1", "0", "1", "0"]
        cat = ["none", "none", "Methylphenidate", "none"]
        if condition == "EC_baseline":
            cat[0] = "Lisdexamfetamine"
        coords = {
            "adhd": ["1", "0", "1", "1"],
            "psychostimulant": med,
            "psychostimulant_category": cat,
            **{c: ["0"] * 4 for c in COVARIATES},
            "feature": np.array(["f0", "f1"], dtype=object),
            "feature_measure": np.array(["m0", "m0"], dtype=object),
            "condition": np.full(4, condition),
        }
        X = np.arange(8, dtype=float).reshape(4, 2)
        container = DataContainer(
            X=X, dims=("obs", "feature"), coords=coords, ids=np.array(["p0", "p1", "p2", "p3"])
        )
        return (
            container,
            pd.DataFrame({"group_id": ["p0", "p1", "p2", "p3"]}),
            np.array([1, 0, 1, 1]),
        )

    p_tsv = tmp_path / "participants.tsv"
    pd.DataFrame(
        [
            {
                "participant_id": "sub-0003",
                "patient_group_id": "p3",
                "age_group": "9-12",
                "adhd": 1,
                "psychostimulant": 1,
            },
            {
                "participant_id": "sub-0001",
                "patient_group_id": "p1",
                "age_group": "9-12",
                "adhd": 0,
                "psychostimulant": 0,
            },
        ]
    ).to_csv(p_tsv, sep="\t", index=False)
    desc_pq = tmp_path / "desc.parquet"
    pd.DataFrame(
        {"subject": ["sub-0003", "sub-0001"], "condition": ["EO_baseline", "EO_baseline"]}
    ).to_parquet(desc_pq, index=False)

    monkeypatch.setattr(medication_contrast, "load_condition_scope", scope)
    plan = _plan(
        embedding_models=["m"],
        embeddings={"input_mode": "foundation_embeddings"},
        metadata=str(p_tsv),
        descriptor_table_path=str(desc_pq),
        exclude_switched_unmedicated=True,
    )
    blocks, meta = medication_contrast.load_children(plan.config, plan)
    assert list(meta.index) == ["p1", "p2"]
    assert all(list(frame.index) == ["p1", "p2"] for frame in blocks.values())
    assert meta.attrs["n_children_two_labels"] == 1
    assert meta.attrs["n_switched_excluded_from_unmed"] == 1


def test_scorer_hook_reproduces_default_path():
    blocks, meta = _children()
    plan = _plan(n_draws=2, n_repeats=1)
    plan.config["models"]["logreg"]["grid"] = {"alpha": [10.0, 1.0]}
    expected_summary, expected_draws = contrasts(blocks, meta, plan, n_jobs=1)
    default = medication_contrast._linear_scorer(blocks, plan, plan.random_state)
    got_summary, got_draws = contrasts(blocks, meta, plan, n_jobs=1, scorer=default)
    assert json.dumps(got_summary, sort_keys=True) == json.dumps(expected_summary, sort_keys=True)
    pd.testing.assert_frame_equal(got_draws, expected_draws)


def test_build_medication_contrast_grid_writes_consumable_json(tmp_path, monkeypatch, request):
    blocks, meta = _children()
    cols = [f"f{i}_ch-Fz" for i in range(6)]
    desc = {f"descriptors_{c}": blocks[f"m_{c}"].set_axis(cols, axis=1) for c in ("EO", "EC")}
    meta.attrs["n_switched_excluded_from_unmed"] = 0
    monkeypatch.setattr(medication_contrast, "load_children", lambda cfg, plan: (desc, meta))
    gf = [{"adhd": [0], "psychostimulant": [0]}, {"adhd": [1], "psychostimulant": [1]}]
    cfg = _config(
        embedding_models=[],
        descriptor_table_path="d.parquet",
        n_draws=2,
        desc="base",
        group_filters=gf,
    )
    cfg["models"]["logreg"]["grid"] = {"alpha": [10.0, 1.0]}
    assert cfg["exclude_switched_unmedicated"] is True
    sch = {"none": {"label": "No matching", "match": []}}
    loaded = load_medication_contrast_grid(
        build_medication_contrast_grid(cfg, schemes=sch, output_path=tmp_path / "g.json")
    )
    tb = yaml.safe_load(
        (request.config.rootpath / "configs/reports/decoding_labels.yaml").read_text()
    )["transfer_blocks"]
    sp = [{"key": "none", "label": "No matching", "plot_label": "No matching"}]
    assert len(extract_normalisation_table(loaded, sp)) == 1
    df_cd = extract_transfer_table(loaded, block_spec=tb["cross_drug"], schemes=sp)
    df_mu = extract_transfer_table(loaded, block_spec=tb["med_to_unmed"], schemes=sp)
    assert (df_cd["n_trained_adhd"].iat[0], df_cd["n_trained_non_adhd"].iat[0]) == (40, 80)
    assert (df_mu["n_trained_adhd"].iat[0], df_mu["n_scored_transfer"].iat[0]) == (80, 40)
    loaded["schemes"]["partial"] = {
        "requested_match": ["sex", "age_group"],
        "against_draws": {
            "realised_match_shares": {"controls": {"sex": 1.0}, "drawn": {"sex": 1.0}}
        },
    }
    with pytest.raises(ValueError, match="not fully realised"):
        extract_normalisation_table(loaded, [{"key": "partial", "label": "P", "plot_label": "P"}])


def test_grid_cli_descriptors_only_without_embedding_paths(tmp_path, monkeypatch, request):
    blocks, meta = _children()
    cols = [f"f{i}_ch-Fz" for i in range(6)]
    desc = {f"descriptors_{c}": blocks[f"m_{c}"].set_axis(cols, axis=1) for c in ("EO", "EC")}
    meta.attrs["n_switched_excluded_from_unmed"] = 0
    seen_models: list[list[str]] = []

    def fake_load(cfg, plan):
        seen_models.append(list(plan.embedding_models))
        return desc, meta

    monkeypatch.setattr(medication_contrast, "load_children", fake_load)
    root = request.config.rootpath
    cohort = root / "configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects/total.yaml"
    out = tmp_path / "grid.json"
    argv = ["grid", "--cohort_config", str(cohort), "--analysis_config", str(root / CONFIG)]
    argv += ["--bids_root", str(tmp_path), "--metadata", str(tmp_path / "participants.tsv")]
    argv += ["--descriptor_table_path", str(tmp_path / "desc.parquet"), "--n_draws", "2"]
    argv += ["--n_jobs", "1", "--schemes", "none", "--output", str(out)]
    medication_contrast.main(argv)
    grid = load_medication_contrast_grid(out)
    assert seen_models == [[]]
    assert list(grid["schemes"]) == ["none"] and grid["counts"]["n_features"] == 6
