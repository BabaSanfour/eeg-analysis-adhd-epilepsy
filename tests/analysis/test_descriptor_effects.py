from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from coco_pipe.io import DataContainer

from eeg_adhd_epilepsy.analysis import dataset, descriptor_effects
from eeg_adhd_epilepsy.utils.config import resolve_cli_config

ANALYSIS = "configs/analyses/descriptor_effects.yaml"
COHORTS = "configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects"
FEATURES = (
    [
        (f"agg_band_ratio_theta_beta_ch-{c}", "band", c, "agg_ratio_theta_beta")
        for c in ("Fz", "Cz", "Pz")
    ]
    + [(f"mean_param_exponent_ch-{c}", "param", c, "mean_exponent") for c in ("Fz", "Cz")]
    + [(f"mean_band_log_abs_alpha_ch-{c}", "band", c, "mean_log_abs_alpha") for c in ("Fz", "Cz")]
)
FKEYS = ("feature", "feature_family", "feature_channel", "feature_measure")
FCOORDS = {k: np.asarray(v, dtype=object) for k, v in zip(FKEYS, zip(*FEATURES))}


def _mock(n_per=120, slope=0.25, single_sex=False, single_age=False, nans=False, seed=0):
    rng, n = np.random.default_rng(seed), 2 * n_per
    ids = np.asarray([f"c{i:03d}" for i in range(n)], dtype=object)
    g = np.array([0] * n_per + [1] * n_per)
    age = rng.uniform(9.0, 12.0, n) if single_age else rng.uniform(5.0, 18.0, n)
    ag = np.where(age < 9, "5-8", np.where(age < 13, "9-12", "13-18")).astype(object)
    sex = np.full(n, "M", dtype=object) if single_sex else np.where(np.arange(n) % 2, "M", "F")
    mats = {}
    for ci, cond in enumerate(("EO_baseline", "EC_baseline")):
        X = np.empty((n, len(FEATURES)))
        for j in range(3):
            b = rng.normal(1.0, 0.5, n_per)
            X[:, j] = np.concatenate([b, b])
        for j in (3, 4):
            X[:, j] = (
                1.5 + slope * g * (age - age.mean()) + 0.2 * (sex == "M") + rng.normal(0, 0.25, n)
            )
        for j in (5, 6):
            X[:, j] = rng.normal(0, 1, n) + 1.5 * g
        if nans and ci == 0:
            X[[n_per, n_per + 1], 5] = X[0, [5, 6]] = X[1, 3] = X[n_per:, 2] = np.nan
        mats[cond] = X

    def build(args, metadata, condition, target_col=None):
        coords = {
            "subject": ids,
            "patient_group_id": ids,
            "session": np.full(n, "01", dtype=object),
            "condition": np.full(n, condition, dtype=object),
            "combined_diagnosis": np.where(g == 1, "ADHD", "Control").astype(object),
            "age": age,
            "age_group": ag,
            "sex": sex,
            **FCOORDS,
        }
        return DataContainer(
            mats[condition].copy(), dims=("obs", "feature"), coords=coords, ids=ids
        )

    return build


def _cfg(tmp_path, cohort="total.yaml"):
    return resolve_cli_config(
        cohort_config=f"{COHORTS}/{cohort}",
        analysis_config=ANALYSIS,
        bids_root=str(tmp_path),
        derivative_root=str(tmp_path / "decoding"),
        descriptor_table_path=str(tmp_path / "table.parquet"),
        n_jobs=1,
    ) | {"n_resamples": 400}


def test_planted_shift_and_tbr_equivalence(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "build_dataset", _mock(seed=7))
    root = descriptor_effects.run(_cfg(tmp_path))
    assert (root / "_SUCCESS").is_file()
    eff = pd.read_csv(root / "effects.csv")
    assert (eff["positive_group"] == "med_adhd").all() and (eff["negative_group"] == "ctrl").all()
    alpha = eff.query("descriptor == 'mean_log_abs_alpha' and sensor == 'mean'")
    assert (alpha["hedges_g"] > 1.0).all() and (alpha["ci95_low"] > 0.0).all()
    tbr = eff.query("descriptor == 'agg_ratio_theta_beta' and sensor in ['mean', 'Fz', 'Cz']")
    assert len(tbr) == 6 and (tbr["equivalent"] == True).all()  # noqa: E712
    assert eff.drop(tbr.index)[["ci90_low", "ci90_high", "equivalent"]].isna().all().all()


def test_planted_age_interaction_and_single_age_skip(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "build_dataset", _mock(40, slope=-0.25, single_sex=True))
    r_male = descriptor_effects.run(_cfg(tmp_path / "m", "male.yaml"))
    age_df = pd.read_csv(r_male / "age_interaction.csv")
    assert (age_df["coef_group_age"] < -0.15).all() and (age_df["ci95_high"] < 0.0).all()
    assert (age_df["p_bootstrap"] >= 2 / 401 - 1e-12).all() and (age_df["p_bootstrap"] < 0.05).all()
    assert (age_df["positive_group"] == "med_adhd").all()
    monkeypatch.setattr(dataset, "build_dataset", _mock(20, single_age=True))
    r_age = descriptor_effects.run(_cfg(tmp_path / "a", "age_9-12.yaml"))
    assert not (r_age / "age_interaction.csv").exists()


def test_nans_are_counted_not_imputed(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "build_dataset", _mock(25, nans=True, seed=3))
    root = descriptor_effects.run(_cfg(tmp_path))
    eo = pd.read_csv(root / "effects.csv").query("condition == 'EO_baseline'")
    fz = eo.query("descriptor == 'mean_log_abs_alpha' and sensor == 'Fz'").iloc[0]
    assert (fz["n_pos"], fz["n_missing_pos"], fz["n_neg"], fz["n_missing_neg"]) == (23, 2, 24, 1)
    pz = eo.query("descriptor == 'agg_ratio_theta_beta' and sensor == 'Pz'").iloc[0]
    assert pd.isna(pz["p_value"]) and pd.isna(pz["q_value"])
    assert eo.drop(pz.name)["q_value"].notna().all()
    age_eo = pd.read_csv(root / "age_interaction.csv").query("condition == 'EO_baseline'")
    exp_fz = age_eo.query("sensor == 'Fz'").iloc[0]
    assert (exp_fz["n"], exp_fz["n_missing"]) == (49, 1)
    summary = json.loads((root / "summary.json").read_text())
    assert summary["n_children"]["EO_baseline"] == {"pos": 25, "neg": 25}
    assert (summary["positive_group"], summary["negative_group"]) == ("med_adhd", "ctrl")


def test_multi_run_child_averages_to_one_row(tmp_path, monkeypatch):
    base = _mock(6, seed=1)

    def build_multi(bad_label=False):
        def build(args, metadata, condition, target_col=None):
            dc = base(args, metadata, condition, target_col)
            if condition != "EO_baseline":
                return dc
            X = dc.X.copy()
            X[1:6, [2, 5, 6]] = np.arange(1.0, 6.0)[:, None]
            X[0, [2, 5, 6]] = [np.nan, 10.0, 10.0]
            run2 = X[0:1].copy()
            run2[0, [2, 5, 6]] = [np.nan, 20.0, np.nan]
            coords = {
                k: np.concatenate([v, v[:1]]) if k not in FCOORDS else v
                for k, v in dc.coords.items()
            }
            if bad_label:
                coords["combined_diagnosis"][-1] = "ADHD"
            ids = np.concatenate([np.asarray(dc.ids, dtype=object), np.array(["c000_r2"])])
            return DataContainer(np.vstack([X, run2]), dims=dc.dims, coords=coords, ids=ids)

        return build

    monkeypatch.setattr(dataset, "build_dataset", build_multi())
    root = descriptor_effects.run(_cfg(tmp_path / "ok") | {"n_resamples": 50})
    eo = pd.read_csv(root / "effects.csv").query("condition == 'EO_baseline'")
    fz = eo.query("descriptor == 'mean_log_abs_alpha' and sensor == 'Fz'").iloc[0]
    cz = eo.query("descriptor == 'mean_log_abs_alpha' and sensor == 'Cz'").iloc[0]
    pz = eo.query("descriptor == 'agg_ratio_theta_beta' and sensor == 'Pz'").iloc[0]
    assert (fz["n_neg"], fz["n_missing_neg"]) == (6, 0) and fz["mean_neg"] == pytest.approx(5.0)
    assert (cz["n_neg"], cz["n_missing_neg"]) == (6, 0) and cz["mean_neg"] == pytest.approx(25 / 6)
    assert (pz["n_neg"], pz["n_missing_neg"]) == (5, 1) and pz["mean_neg"] == pytest.approx(3.0)
    summary = json.loads((root / "summary.json").read_text())
    assert summary["n_children"]["EO_baseline"] == {"pos": 6, "neg": 6}
    assert summary["n_children_multi_run"] == {"EO_baseline": 1, "EC_baseline": 0}

    monkeypatch.setattr(dataset, "build_dataset", build_multi(bad_label=True))
    with pytest.raises(ValueError, match="Inconsistent 'y'"):
        descriptor_effects.run(_cfg(tmp_path / "bad") | {"n_resamples": 50})
