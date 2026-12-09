import json
import logging

import numpy as np
import pandas as pd
import yaml
from coco_pipe.io import DataContainer

from eeg_adhd_epilepsy.analysis import medication_contrast
from eeg_adhd_epilepsy.analysis.dataset import matched_draw
from eeg_adhd_epilepsy.analysis.medication_contrast import (
    _drug_transfer,
    contrasts,
    covariate_block,
    load_children,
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
            epilepsy = int(rng.integers(2))
            asm_resistant = int(rng.integers(2)) if epilepsy else 0
            rows.append(
                {
                    "adhd": "0" if name == "control" else "1",
                    "psychostimulant": "1"
                    if name in ("Methylphenidate", "Lisdexamfetamine")
                    else "0",
                    "psychostimulant_category": name,
                    "epilepsy": str(epilepsy),
                    "asm_resistant": str(asm_resistant),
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
    chosen = matched_draw(pool, reference, np.random.default_rng(0), COVARIATES)
    assert chosen.is_unique and chosen.isin(pool.index).all()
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
    chosen = matched_draw(pool, reference, np.random.default_rng(0), covariates=(), ratio=2)
    assert len(chosen) == 2 * len(reference) and chosen.is_unique
    blocks, meta = _children()
    summary, _ = contrasts(blocks, meta, _plan(n_draws=2, match=[]))
    assert summary["matched_on"] == [] and "difference" in summary["unmedicated_vs_control"]


def test_config_includes_asm_resistant_in_covariates_and_match():
    cfg = load_yaml_config(CONFIG)
    assert "asm_resistant" in cfg["covariates"]
    assert "asm_resistant" in cfg["match"]
    assert "source_dataset" not in cfg["covariates"]
    assert "source_dataset" not in cfg["match"]


def test_missing_asm_resistant_in_epilepsy_is_reported_without_imputing(monkeypatch, caplog):
    child_ids = ["c1", "c2", "c3"]
    container = DataContainer(
        X=np.ones((3, 2), dtype=np.float32),
        dims=("obs", "feature"),
        coords={
            "feature": np.asarray(["e0", "e1"], dtype=object),
            "adhd": np.asarray([0, 1, 1]),
            "psychostimulant": np.asarray([0, 0, 1]),
            "psychostimulant_category": np.asarray(
                ["No Psychostimulant", "No Psychostimulant", "Methylphenidate"], dtype=object
            ),
            "epilepsy": np.asarray([1, 1, 1]),
            "asm_resistant": np.asarray([0.0, 1.0, np.nan]),
            "autism": np.asarray([0, 0, 0]),
            "age_group": np.asarray(["9-12", "9-12", "9-12"], dtype=object),
            "sex": np.asarray(["M", "M", "M"], dtype=object),
        },
        ids=np.asarray(child_ids, dtype=object),
        meta={},
    )
    meta_rows = pd.DataFrame({"group_id": child_ids})
    monkeypatch.setattr(
        medication_contrast,
        "load_condition_scope",
        lambda scope_config, condition, target: (container, meta_rows, np.array([0, 1, 1])),
    )
    config = _config(embedding_models=["cbramod"])
    plan = build_medication_contrast_plan(config)

    with caplog.at_level(logging.WARNING):
        _, meta = load_children(config, plan)
    assert "c3" in caplog.text and "asm_resistant" in caplog.text
    assert meta.loc["c1", "asm_resistant"] == "0"
    assert meta.loc["c2", "asm_resistant"] == "1"
    assert pd.isna(meta.loc["c3", "asm_resistant"])

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        cov = covariate_block(meta, plan)
    assert "c3" in caplog.text
    assert not any(col.endswith("_nan") for col in cov.columns)
    dre_cols = [col for col in cov.columns if col.startswith("asm_resistant_")]
    assert dre_cols == ["asm_resistant_0", "asm_resistant_1"]
    assert cov.loc["c3", dre_cols].isna().all()

    # Missing matching covariates are never matched as a "nan" cell in matched_draw.
    ref = pd.DataFrame({"asm_resistant": ["0", np.nan]}, index=["r1", "r2"])
    pool = pd.DataFrame({"asm_resistant": ["0", np.nan]}, index=["p1", "p2"])
    chosen = matched_draw(pool, ref, np.random.default_rng(0), ["asm_resistant"])
    assert list(chosen) == ["p1"]
