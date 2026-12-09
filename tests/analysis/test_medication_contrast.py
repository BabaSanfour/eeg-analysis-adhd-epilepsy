import json

import numpy as np
import pandas as pd
import pytest
import yaml

from eeg_adhd_epilepsy.analysis import medication_contrast
from eeg_adhd_epilepsy.analysis.dataset import matched_draw
from eeg_adhd_epilepsy.analysis.medication_contrast import (
    _drug_transfer,
    auc,
    contrast_scores,
    contrasts,
    covariate_block,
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
