from __future__ import annotations

import json

import numpy as np
import pandas as pd
from coco_pipe.io import DataContainer

from eeg_adhd_epilepsy.analysis import dataset, descriptor_effects
from eeg_adhd_epilepsy.utils.config import resolve_cli_config

CONDITIONS = ["EO_baseline", "EC_baseline"]
ANALYSIS_CONFIG = "configs/analyses/descriptor_effects.yaml"
TOTAL_COHORT = "configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects/total.yaml"
AGE_COHORT = "configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects/age_9-12.yaml"
MALE_COHORT = "configs/cohorts/medicated_adhd_vs_controls/pooled/01_all_subjects/male.yaml"

FEATURES = [
    ("agg_band_ratio_theta_beta_ch-Fz", "band", "Fz", "agg_ratio_theta_beta"),
    ("agg_band_ratio_theta_beta_ch-Cz", "band", "Cz", "agg_ratio_theta_beta"),
    ("agg_band_ratio_theta_beta_ch-Pz", "band", "Pz", "agg_ratio_theta_beta"),
    ("mean_param_exponent_ch-Fz", "param", "Fz", "mean_exponent"),
    ("mean_param_exponent_ch-Cz", "param", "Cz", "mean_exponent"),
    ("mean_param_offset_ch-Fz", "param", "Fz", "mean_offset"),
    ("mean_param_offset_ch-Cz", "param", "Cz", "mean_offset"),
    ("mean_band_log_abs_alpha_ch-Fz", "band", "Fz", "mean_log_abs_alpha"),
    ("mean_band_log_abs_alpha_ch-Cz", "band", "Cz", "mean_log_abs_alpha"),
]


def _synthetic_builder(
    *,
    n_per_group: int = 120,
    alpha_shift: float = 1.5,
    identical_tbr: bool = True,
    age_interaction_slope: float = 0.25,
    single_sex: bool = False,
    single_age_group: bool = False,
    inject_nans: bool = False,
    add_two_label_child: bool = False,
    seed: int = 0,
):
    """Build a mock ``dataset.build_dataset`` returning realistic descriptor containers."""
    rng = np.random.default_rng(seed)
    n_children = 2 * n_per_group
    children = [f"c{i:03d}" for i in range(n_children)]
    group = np.array([0] * n_per_group + [1] * n_per_group, dtype=int)
    diagnosis = np.where(group == 1, "ADHD", "Control")
    if single_age_group:
        age = rng.uniform(9.0, 12.0, size=n_children)
        age_group = np.full(n_children, "9-12", dtype=object)
    else:
        age = rng.uniform(5.0, 18.0, size=n_children)
        age_group = np.where(age < 9.0, "5-8", np.where(age < 13.0, "9-12", "13-18")).astype(object)
    sex = (
        np.full(n_children, "M", dtype=object)
        if single_sex
        else np.where(np.arange(n_children) % 2 == 0, "F", "M").astype(object)
    )
    sex_num = (sex == "M").astype(float)
    age_c = age - age.mean()

    by_condition: dict[str, np.ndarray] = {}
    for cond_i, cond in enumerate(CONDITIONS):
        X = np.empty((n_children, len(FEATURES)), dtype=float)
        # TBR on Fz, Cz, Pz: identical group values when testing equivalence.
        for col_i in range(3):
            if identical_tbr:
                base = rng.normal(1.0, 0.5, size=n_per_group)
                X[:, col_i] = np.concatenate([base, base])
            else:
                X[:, col_i] = rng.normal(1.0, 0.5, size=n_children)
        # Aperiodic exponent (planted positive group x age interaction)
        for col_i in (3, 4):
            X[:, col_i] = (
                1.5
                + 0.1 * group
                - 0.05 * age_c
                + age_interaction_slope * group * age_c
                + 0.2 * sex_num
                + rng.normal(0.0, 0.25, size=n_children)
            )
        # Aperiodic offset (planted negative group x age interaction)
        for col_i in (5, 6):
            X[:, col_i] = (
                0.5
                - 0.1 * group
                - 0.03 * age_c
                - age_interaction_slope * group * age_c
                + 0.1 * sex_num
                + rng.normal(0.0, 0.25, size=n_children)
            )
        # Log alpha power (planted group shift)
        for col_i in (7, 8):
            X[:, col_i] = rng.normal(0.0, 1.0, size=n_children) + alpha_shift * group
        if inject_nans and cond_i == 0:
            # Missing one sensor for two positive children and both sensors for one negative child
            X[n_per_group, 7] = np.nan
            X[n_per_group + 1, 7] = np.nan
            X[0, 7] = np.nan
            X[0, 8] = np.nan
            # Missing exponent on Fz for one child
            X[1, 3] = np.nan
            # Entire positive group undefined on TBR Pz -> NaN p-value must not taint valid q-values
            X[n_per_group:, 2] = np.nan
        by_condition[cond] = X

    def build(args, metadata, condition, target_col=None):
        X = by_condition[condition].copy()
        c_ids = list(children)
        c_diag = list(diagnosis)
        c_age = list(age)
        c_ag = list(age_group)
        c_sex = list(sex)
        if add_two_label_child:
            # One extra child appears as Control in EO and ADHD in EC.
            c_ids.append("c_conflict")
            c_diag.append("Control" if condition == CONDITIONS[0] else "ADHD")
            c_age.append(11.0)
            c_ag.append("9-12")
            c_sex.append("M")
            X = np.vstack([X, np.zeros((1, X.shape[1]))])

        n = len(c_ids)
        return DataContainer(
            X=X,
            dims=("obs", "feature"),
            coords={
                "subject": np.asarray(c_ids, dtype=object),
                "patient_group_id": np.asarray(c_ids, dtype=object),
                "session": np.full(n, "01", dtype=object),
                "condition": np.full(n, condition, dtype=object),
                "combined_diagnosis": np.asarray(c_diag, dtype=object),
                "age": np.asarray(c_age, dtype=float),
                "age_group": np.asarray(c_ag, dtype=object),
                "sex": np.asarray(c_sex, dtype=object),
                "feature": np.asarray([f[0] for f in FEATURES], dtype=object),
                "feature_family": np.asarray([f[1] for f in FEATURES], dtype=object),
                "feature_channel": np.asarray([f[2] for f in FEATURES], dtype=object),
                "feature_measure": np.asarray([f[3] for f in FEATURES], dtype=object),
            },
            ids=np.asarray([f"{cid}_{condition}" for cid in c_ids], dtype=object),
            meta={
                "dropped_feature_columns": pd.DataFrame(
                    {
                        "column": ["mean_param_alpha_peak_freq_ch-Fz"],
                        "drop_reason": ["missing_rate"],
                    }
                )
            },
        )

    return build


def _run_config(tmp_path, cohort_path: str, **overrides):
    config = resolve_cli_config(
        cohort_config=cohort_path,
        analysis_config=ANALYSIS_CONFIG,
        bids_root=str(tmp_path),
        derivative_root=str(tmp_path / "decoding"),
        descriptor_table_path=str(tmp_path / "sensor_recording_features.parquet"),
        n_jobs=1,
    )
    config |= {"n_resamples": 400, **overrides}
    return config


def test_planted_shift_tbr_equivalence_and_age_interaction(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dataset,
        "build_dataset",
        _synthetic_builder(
            n_per_group=120,
            alpha_shift=1.5,
            identical_tbr=True,
            age_interaction_slope=0.25,
            add_two_label_child=True,
            seed=7,
        ),
    )
    root = descriptor_effects.run(_run_config(tmp_path, TOTAL_COHORT))

    assert (root / "_SUCCESS").is_file()
    effects = pd.read_csv(root / "effects.csv")
    age_df = pd.read_csv(root / "age_interaction.csv")
    summary = json.loads((root / "summary.json").read_text())

    # Planted positive shift on log alpha power: Hedges' g > 0 with 95% CI excluding 0.
    alpha_mean = effects[
        (effects["descriptor"] == "mean_log_abs_alpha") & (effects["sensor"] == "mean")
    ]
    assert len(alpha_mean) == 2
    assert (alpha_mean["hedges_g"] > 1.0).all()
    assert (alpha_mean["ci95_low"] > 0.0).all()
    assert (alpha_mean["q_value"] < 0.01).all()

    # Identical groups on TBR: equivalent == True on mean, Fz, Cz; empty elsewhere.
    tbr_tested = effects[
        (effects["descriptor"] == "agg_ratio_theta_beta")
        & (effects["sensor"].isin(["mean", "Fz", "Cz"]))
    ]
    assert len(tbr_tested) == 6
    assert tbr_tested["ci90_low"].notna().all() and tbr_tested["ci90_high"].notna().all()
    assert (tbr_tested["equivalent"] == True).all()  # noqa: E712

    non_tbr = effects.drop(index=tbr_tested.index)
    assert non_tbr["ci90_low"].isna().all()
    assert non_tbr["ci90_high"].isna().all()
    assert non_tbr["equivalent"].isna().all()

    # Planted group x age slope recovered with right sign (positive exponent, negative offset).
    exp_rows = age_df[age_df["descriptor"] == "mean_exponent"]
    off_rows = age_df[age_df["descriptor"] == "mean_offset"]
    assert set(exp_rows["sensor"]) == {"mean", "Fz", "Cz"}
    assert (exp_rows["coef_group_age"] > 0.15).all() and (exp_rows["ci95_low"] > 0.0).all()
    assert (exp_rows["p_value"] < 0.05).all()
    assert (off_rows["coef_group_age"] < -0.15).all() and (off_rows["ci95_high"] < 0.0).all()

    # Summary reports group counts, excluded two-label child, QC-dropped columns, headline rows.
    assert summary["n_children"]["total"] == {"pos": 120, "neg": 120}
    assert summary["children_left_out"]["two_labels"] == ["c_conflict"]
    assert len(summary["columns_dropped_by_qc"]["EO_baseline"]) == 1
    assert len(summary["tbr_effects"]) == 6
    assert len(summary["aperiodic_channel_mean_effects"]) == 4
    assert len(summary["aperiodic_channel_mean_age_interaction"]) == 4


def test_single_age_group_cohort_skips_age_interaction(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dataset,
        "build_dataset",
        _synthetic_builder(n_per_group=20, single_age_group=True, seed=1),
    )
    root = descriptor_effects.run(_run_config(tmp_path, AGE_COHORT))

    assert (root / "_SUCCESS").is_file()
    assert (root / "effects.csv").is_file()
    assert not (root / "age_interaction.csv").exists()
    summary = json.loads((root / "summary.json").read_text())
    assert summary["age_interaction_run"] is False
    assert summary["aperiodic_channel_mean_age_interaction"] == []


def test_single_sex_cohort_drops_constant_covariate_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dataset,
        "build_dataset",
        _synthetic_builder(n_per_group=35, age_interaction_slope=-0.25, single_sex=True, seed=2),
    )
    root = descriptor_effects.run(_run_config(tmp_path, MALE_COHORT))

    age_df = pd.read_csv(root / "age_interaction.csv")
    exp_mean = age_df[(age_df["descriptor"] == "mean_exponent") & (age_df["sensor"] == "mean")]
    assert len(exp_mean) == 2
    assert (exp_mean["coef_group_age"] < -0.15).all()
    assert (exp_mean["ci95_high"] < 0.0).all()
    assert (exp_mean["n"] == 70).all()


def test_nan_values_are_counted_and_not_imputed(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dataset,
        "build_dataset",
        _synthetic_builder(n_per_group=25, inject_nans=True, seed=3),
    )
    root = descriptor_effects.run(_run_config(tmp_path, TOTAL_COHORT))

    effects = pd.read_csv(root / "effects.csv")
    age_df = pd.read_csv(root / "age_interaction.csv")

    eo = effects[effects["condition"] == "EO_baseline"]
    eo_alpha_fz = eo[(eo["descriptor"] == "mean_log_abs_alpha") & (eo["sensor"] == "Fz")].iloc[0]
    assert eo_alpha_fz["n_pos"] == 23 and eo_alpha_fz["n_missing_pos"] == 2
    assert eo_alpha_fz["n_neg"] == 24 and eo_alpha_fz["n_missing_neg"] == 1
    assert np.isfinite(eo_alpha_fz["q_value"])

    # Child c000 is NaN on both Fz and Cz so its channel mean stays NaN;
    # the two positive children missing only Fz still have Cz so channel mean is defined.
    eo_alpha_mean = eo[(eo["descriptor"] == "mean_log_abs_alpha") & (eo["sensor"] == "mean")].iloc[
        0
    ]
    assert eo_alpha_mean["n_pos"] == 25 and eo_alpha_mean["n_missing_pos"] == 0
    assert eo_alpha_mean["n_neg"] == 24 and eo_alpha_mean["n_missing_neg"] == 1

    # Entirely NaN positive group on TBR Pz keeps NaN stats without tainting valid rows' q-values.
    eo_tbr_pz = eo[(eo["descriptor"] == "agg_ratio_theta_beta") & (eo["sensor"] == "Pz")].iloc[0]
    assert eo_tbr_pz["n_pos"] == 0 and eo_tbr_pz["n_missing_pos"] == 25
    assert pd.isna(eo_tbr_pz["hedges_g"])
    assert pd.isna(eo_tbr_pz["p_value"]) and pd.isna(eo_tbr_pz["q_value"])
    assert eo.drop(index=eo_tbr_pz.name)["q_value"].notna().all()

    # Missing exponent on Fz for one child leaves it out of Fz age_interaction and counts it.
    eo_exp_fz = age_df[
        (age_df["condition"] == "EO_baseline")
        & (age_df["descriptor"] == "mean_exponent")
        & (age_df["sensor"] == "Fz")
    ].iloc[0]
    assert eo_exp_fz["n"] == 49 and eo_exp_fz["n_missing"] == 1
