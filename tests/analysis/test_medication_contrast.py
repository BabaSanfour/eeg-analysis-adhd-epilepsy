import json

import numpy as np
import pandas as pd
import pytest
import yaml
from coco_pipe.decoding import Experiment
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
    widen_group_filters,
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
    # the cohort as run: every ADHD child
    used = yaml.safe_load((root / "config_used.yaml").read_text())
    assert used["group_filters"][1] == {"adhd": [1]}
    unmedicated = summary["unmedicated_vs_control"]
    assert unmedicated["reference_auc"]["median"] > 0.75 > unmedicated["drawn_auc"]["95"][1]
    assert unmedicated["share_of_draws_reference_higher"] == 1.0
    assert unmedicated["covariates_auc"]["median"] < 0.65  # matched: covariates carry nothing
    assert summary["medicated_vs_unmedicated"]["auc_median"] > 0.6
    assert 0.0 < summary["axis"]["normalisation_index"]["median"] < 0.5
    # unmedicated children lie beyond the medicated ones on the medicated-vs-control axis
    assert summary["transfer"]["adhd_index"]["median"] > 1.0
    assert "methylphenidate_on_lisdexamfetamine_axis_index" in summary["drug_transfer"]
    # both drugs shift equally: no consistent difference between them (5 draws: noisy median)
    assert abs(summary["lisdexamfetamine_vs_control"]["difference"]["median"]) < 0.15
    assert len(draws) == 5 and "normalisation_index" in draws


def test_widen_group_filters_keeps_every_adhd_child_and_the_family_filters():
    source = _config(
        group_filters=[
            {"adhd": [0], "psychostimulant": [0], "epilepsy": [0]},
            {"adhd": [1], "psychostimulant": [1], "epilepsy": [0]},
        ]
    )
    out = widen_group_filters(source)
    assert out["group_filters"] == [
        {"adhd": [0], "psychostimulant": [0], "epilepsy": [0]},
        {"adhd": [1], "epilepsy": [0]},
    ]
    # Does not mutate the input config in place
    assert source["group_filters"][1]["psychostimulant"] == [1]


def test_run_skips_contrasts_whose_groups_are_too_small():
    blocks, meta = _children()
    meta = meta.drop(meta.index[meta.psychostimulant_category == "unmedicated"][5:])
    summary, _ = contrasts(blocks, meta, _plan(n_draws=2))
    assert "skipped" in summary["unmedicated_vs_control"] and "skipped" in summary["axis"]
    assert "skipped" in summary["transfer"]
    assert "difference" in summary["lisdexamfetamine_vs_control"]


def test_a_contrast_whose_fit_fails_is_skipped():
    blocks, meta = _children()
    blocks = {name: block.assign(nan=np.nan) for name, block in blocks.items()}
    summary, _ = contrasts(blocks, meta, _plan(n_draws=1))
    assert "skipped" in summary["unmedicated_vs_control"] and "skipped" in summary["axis"]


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

    # the same shift for both drugs transfers; methylphenidate without an effect does not
    assert indices((1.5, 1.5)) > 0.6
    assert indices((0.0, 1.5)) < 0.3


def test_unmatched_draws_are_random_draws_of_the_reference_size():
    _, meta = _children()
    reference = meta[meta.psychostimulant_category == "unmedicated"]
    pool = meta[meta.psychostimulant == "1"]
    chosen, sets, used = matched_draw(
        pool, reference, np.random.default_rng(0), covariates=(), ratio=2
    )
    assert len(chosen) == 2 * len(reference) and chosen.is_unique and sets is None and used == []
    blocks, meta = _children()
    summary, draws = contrasts(blocks, meta, _plan(n_draws=2, match=[]))
    assert summary["matched_on"] == [] and summary["realised_match_shares"] == {"none": 1.0}
    assert (draws["medicated_vs_unmedicated_matched_on"] == "none").all()
    assert "difference" in summary["unmedicated_vs_control"]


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
    assert draws["medicated_vs_unmedicated_matched_on"].tolist() == [dropped, dropped]
    assert summary["unmedicated_vs_control"]["realised_match_shares"] == {
        "controls": {full: 1.0},
        "drawn": {dropped: 1.0},
    }
    assert summary["medicated_vs_unmedicated"]["realised_match_shares"] == {dropped: 1.0}
    assert {full, dropped} <= set(summary["realised_match_shares"])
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
        cfg = _config(embedding_models=["m"], descriptor_table_path="table.parquet")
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
    short = (meta.psychostimulant == "1") & (meta.epilepsy == "1") & (meta.age_group == "9-12")
    meta.loc[short, "sex"] = "M"

    fits: dict[int, list[dict[str, str]]] = {4: [], 5: [], 6: []}
    orig_run = Experiment.run

    def spy_run(self, X, y, *, groups=None, sample_ids=None, **kw):
        if X.shape[1] in fits:
            assert groups is not None
            fits[X.shape[1]].append(dict(zip(sample_ids, groups, strict=True)))
        return orig_run(self, X, y, groups=groups, sample_ids=sample_ids, **kw)

    monkeypatch.setattr(Experiment, "run", spy_run)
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
        "descriptors__medicated_vs_unmedicated",
        "descriptors__normalisation_index",
    } <= set(draws.columns)
    assert fits[6] == fits[5] and len(fits[6]) == len(fits[4])
    assert all(
        d == {k: v for k, v in m.items() if k != meta.index[0]}
        for m, d in zip(fits[6], fits[4], strict=True)
    )
    full, dropped = ",".join(COVARIATES), ",".join(COVARIATES[:-1])
    assert draws["unmedicated_vs_control_controls_matched_on"].tolist() == [full, full]
    assert draws["unmedicated_vs_control_drawn_matched_on"].tolist() == [dropped, dropped]
    assert {full, dropped} <= set(summary["realised_match_shares"])


def test_load_children_drops_two_label_children(monkeypatch):
    def scope(config, condition, target):
        med = ["0", "0", "1"] if condition == "EO_baseline" else ["1", "0", "1"]
        cat = ["none", "none", "Methylphenidate"]
        if condition == "EC_baseline":
            cat[0] = "Lisdexamfetamine"
        coords = {
            "adhd": ["1", "0", "1"],
            "psychostimulant": med,
            "psychostimulant_category": cat,
            **{c: ["0"] * 3 for c in COVARIATES},
        }
        container = DataContainer(X=np.ones((3, 2)), dims=("obs", "feature"), coords=coords)
        return container, pd.DataFrame({"group_id": ["p0", "p1", "p2"]}), np.array([1, 0, 1])

    monkeypatch.setattr(medication_contrast, "load_condition_scope", scope)
    plan = _plan(embedding_models=["m"], embeddings={"input_mode": "foundation_embeddings"})
    blocks, meta = medication_contrast.load_children(plan.config, plan)
    assert list(meta.index) == ["p1", "p2"]
    assert all(list(frame.index) == ["p1", "p2"] for frame in blocks.values())
    assert meta.attrs["n_children_two_labels"] == 1


def test_scorer_hook_reproduces_default_path():
    blocks, meta = _children()
    plan = _plan(n_draws=2, n_repeats=1)
    plan.config["models"]["logreg"]["grid"] = {"alpha": [10.0, 1.0]}
    expected_summary, expected_draws = contrasts(blocks, meta, plan, n_jobs=1)

    default = medication_contrast._linear_scorer(blocks, plan, plan.random_state)
    seen_keys = []

    def stub(y, groups, outside, key):
        seen_keys.append((key, outside is not None))
        return default(y, groups, outside, key)

    got_summary, got_draws = contrasts(blocks, meta, plan, n_jobs=1, scorer=stub)
    assert json.dumps(got_summary, sort_keys=True) == json.dumps(expected_summary, sort_keys=True)
    pd.testing.assert_frame_equal(got_draws, expected_draws)
    assert any(has_extra for _, has_extra in seen_keys)
    assert any(not has_extra for _, has_extra in seen_keys)
    assert {fit for (_, fit, _), _ in seen_keys} >= {
        "unmedicated_vs_control_ref",
        "unmedicated_vs_control_drawn",
        "medicated_vs_unmedicated",
        "axis",
        "transfer",
        "drug_transfer_ref",
        "drug_transfer_other",
    }
    dt = expected_summary["drug_transfer"]
    assert "lisdexamfetamine_own_auc" in dt and "methylphenidate_own_auc" in dt
    assert "lisdexamfetamine_model_on_methylphenidate_auc" in dt
    assert "methylphenidate_model_on_lisdexamfetamine_auc" in dt
    assert (dt["n_trained_adhd"], dt["n_trained_non_adhd"], dt["n_scored_transfer"]) == (40, 80, 40)
    tr = expected_summary["transfer"]
    assert (tr["n_trained_adhd"], tr["n_trained_non_adhd"], tr["n_scored_transfer"]) == (80, 80, 40)


def test_descriptors_only_plan_allows_empty_embedding_models():
    cfg = _config(embedding_models=[], descriptor_table_path="descriptors.parquet")
    plan = build_medication_contrast_plan(cfg, require_embedding_models=False)
    assert plan.embedding_models == []


def test_contrast_grid_loaders_and_guards(tmp_path, request):
    lbls = yaml.safe_load(
        (request.config.rootpath / "configs/reports/decoding_labels.yaml").read_text()
    )
    tb = lbls["transfer_blocks"]
    iv = lambda m: {"median": m, "95": [m - 0.05, m + 0.05]}  # noqa: E731
    ad = dict(n_draws=100, n_reference=49, n_controls=98, share_of_draws_reference_higher=0.35)
    ad |= dict(reference_auc=iv(0.62), drawn_auc=iv(0.64), difference=iv(-0.02))
    dt = dict(n_draws=100, n_reference=112, n_controls=224, methylphenidate_own_auc=iv(0.58))
    dt |= dict(
        lisdexamfetamine_own_auc=iv(0.57), methylphenidate_model_on_lisdexamfetamine_auc=iv(0.59)
    )
    dt["lisdexamfetamine_model_on_methylphenidate_auc"] = iv(0.58)
    tr = dict(unmedicated_vs_control_auc=iv(0.52), medicated_vs_control_auc=iv(0.60))
    fr = dict(against_draws=True, drug_transfer=True, transfer=True)
    sc = dict(fully_realised=fr, against_draws=ad, drug_transfer=dt, transfer=tr)
    part = {"fully_realised": {"against_draws": False, "drug_transfer": False}}
    grid = {"feature_names": ["band_abs_alpha_ch-Fz"], "schemes": {"none": sc, "all_five": part}}
    gp = tmp_path / "grid.json"
    gp.write_text(json.dumps(grid), encoding="utf-8")
    loaded = load_medication_contrast_grid(gp)
    sp = [{"key": "none", "label": "No matching", "plot_label": "No matching"}]
    assert extract_normalisation_table(loaded, sp)["diff_unmed_minus_med_median"].iat[0] == -0.02
    df_cd = extract_transfer_table(loaded, block_spec=tb["cross_drug"], schemes=sp)
    assert len(df_cd) == 4 and (
        df_cd["n_trained_adhd"].iat[0],
        df_cd["n_trained_non_adhd"].iat[0],
        df_cd["n_scored_transfer"].iat[0],
    ) == (112, 224, 112)
    df_mu = extract_transfer_table(loaded, block_spec=tb["med_to_unmed"], schemes=sp)
    assert len(df_mu) == 2 and (
        df_mu["n_trained_adhd"].iat[0],
        df_mu["n_trained_non_adhd"].iat[0],
        df_mu["n_scored_transfer"].iat[0],
    ) == (98, 98, 49)
    with pytest.raises(KeyError):
        extract_normalisation_table(loaded, [{"key": "bogus", "label": "B", "plot_label": "B"}])
    with pytest.raises(ValueError, match="not fully realised"):
        extract_normalisation_table(loaded, [{"key": "all_five", "label": "A", "plot_label": "A"}])


def test_build_medication_contrast_grid_writes_consumable_json(tmp_path, monkeypatch, request):
    blocks, meta = _children()
    desc_blocks = {
        "descriptors_EO": blocks["m_EO"].set_axis([f"f{i}_ch-Fz" for i in range(6)], axis=1),
        "descriptors_EC": blocks["m_EC"].set_axis([f"f{i}_ch-Fz" for i in range(6)], axis=1),
    }
    meta.attrs["n_switched_excluded_from_unmed"] = 0
    monkeypatch.setattr(medication_contrast, "load_children", lambda cfg, plan: (desc_blocks, meta))
    cfg = _config(
        embedding_models=[],
        descriptor_table_path="descriptors.parquet",
        n_draws=2,
        n_repeats=1,
        desc="base",
        group_filters=[
            {"adhd": [0], "psychostimulant": [0]},
            {"adhd": [1], "psychostimulant": [1]},
        ],
    )
    cfg["models"]["logreg"]["grid"] = {"alpha": [10.0, 1.0]}
    out_p = build_medication_contrast_grid(
        cfg,
        schemes={"none": {"label": "No matching", "match": []}},
        output_path=tmp_path / "medication_contrast_grid.json",
    )
    loaded = load_medication_contrast_grid(out_p)
    lbls = yaml.safe_load(
        (request.config.rootpath / "configs/reports/decoding_labels.yaml").read_text()
    )
    sp = [{"key": "none", "label": "No matching", "plot_label": "No matching"}]
    assert len(extract_normalisation_table(loaded, sp)) == 1
    df_cd = extract_transfer_table(
        loaded, block_spec=lbls["transfer_blocks"]["cross_drug"], schemes=sp
    )
    df_mu = extract_transfer_table(
        loaded, block_spec=lbls["transfer_blocks"]["med_to_unmed"], schemes=sp
    )
    assert (df_cd["n_trained_adhd"].iat[0], df_cd["n_trained_non_adhd"].iat[0]) == (40, 80)
    assert (
        df_mu["n_trained_adhd"].iat[0],
        df_mu["n_trained_non_adhd"].iat[0],
        df_mu["n_scored_transfer"].iat[0],
    ) == (80, 80, 40)

    # Verify _switched_unmedicated_ids excludes ADHD children with a medicated recording.
    part_p = tmp_path / "participants.tsv"
    pd.DataFrame(
        {
            "participant_id": ["sub-0001", "sub-0002", "sub-0003"],
            "patient_group_id": ["g1", "g1", "g2"],
            "age_group": ["9-12", "9-12", "9-12"],
            "adhd": [1, 1, 1],
            "psychostimulant": [0, 1, 0],
        }
    ).to_csv(part_p, sep="\t", index=False)
    rec_p = tmp_path / "rec.parquet"
    pd.DataFrame(
        {"subject": ["0001", "0002", "0003"], "condition": ["EC_baseline"] * 3}
    ).to_parquet(rec_p, index=False)
    assert medication_contrast._switched_unmedicated_ids(
        part_p, rec_p, ["EC_baseline", "EO_baseline"]
    ) == {"g1"}
