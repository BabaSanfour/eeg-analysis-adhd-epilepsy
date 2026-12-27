"""Feature-type, electrode, SFS-10, and sensitivity attribution summaries."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from coco_pipe.decoding import read_sweep
from coco_pipe.descriptors import naming as cpn
from coco_pipe.io import read_table, write_json
from coco_pipe.utils import resolve_n_jobs, run_task_batch

from eeg_adhd_epilepsy.analysis import decoding_summary as dsum
from eeg_adhd_epilepsy.analysis import descriptor_catalog as dc
from eeg_adhd_epilepsy.io.decoding import load_cell_predictions
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.constants import BASIC_1020_CHANNELS
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config


def summarize_slices(
    matrices_by_scope: Mapping[str, tuple[xr.DataArray, pd.DataFrame]],
    slices: Sequence[tuple[dict[str, Any], str, Sequence[str]]],
    *,
    group_id: str,
    config: Mapping[str, Any],
    flip_cache: dict[tuple[str, ...], Any],
) -> list[dict[str, Any]]:
    """Run ``summarize_chance`` over query-selected slices using whole-cohort matched flips."""
    chance_kw = dict(config["chance"])
    n_shuffles, seed = int(chance_kw["n_shuffles"]), int(chance_kw["seed"])
    rows: list[dict[str, Any]] = []
    for tag, query_text, scopes in slices:
        scope_key = tuple(str(scope) for scope in scopes)
        if scope_key not in flip_cache:
            datasets = [matrices_by_scope[s][0] for s in scope_key]
            flip_cache[scope_key] = dsum.draw_matched_flips(
                datasets, n_shuffles=n_shuffles, seed=seed
            )
        sliced = {}
        for scope in scope_key:
            scores, meta = matrices_by_scope[scope]
            selected = meta.query(query_text)
            if not selected.empty:
                sliced[scope] = (scores.isel(analysis=selected.index.to_numpy()), selected)
        if not sliced:
            continue
        chance = dsum.summarize_chance(
            sliced, required_scopes=list(sliced), matched_flips=flip_cache[scope_key], **chance_kw
        )
        chance.pop("n_analyses_total", None)
        best_scope = chance.get("best_scope", chance["scope"])
        rows.append({**chance, "best_scope": best_scope, "group_id": group_id, **tag})
    return rows


def summarize_sfs10_selections(
    fits_df: pd.DataFrame,
    results_root: str | Path,
    *,
    group: Mapping[str, Any],
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read SFS-10 fold picks via ``coco_pipe.decoding.read_sweep`` and return fold pick rates."""
    sub_fits = fits_df.query(
        "matched and kind == 'descriptors' and representation == 'recording' "
        "and status == 'success' and analysis_mode == 'flat' and selection_mode == 'sfs' "
        f"and cohort == {str(group['cohort'])!r} and target == {str(group['target'])!r}"
    )
    sub_fits = sub_fits[sub_fits["scope"].isin(config["scopes"])]
    sweeps: dict[Path, Any] = {}
    root, fold_frames, n_folds = Path(results_root).expanduser(), [], 0
    for fit_idx, (_, fit_row) in enumerate(sub_fits.iterrows()):
        variant, _, cohort_name, run_name, raw_fit = str(fit_row["fit"]).split("__", 4)
        run_dir = root / str(config["variants"][variant]) / f"{cohort_name}_matched" / run_name
        if run_dir not in sweeps:
            sweeps[run_dir] = read_sweep(run_dir)
        selected = sweeps[run_dir].result(raw_fit).get_selected_features(str(fit_row["model"]))
        n_folds += int(selected["Fold"].nunique())
        picked = selected.loc[selected["Selected"].astype(bool), ["Fold", "FeatureName"]]
        fold_frames.append(picked.assign(fit_idx=fit_idx))

    all_picked = pd.concat(fold_frames, ignore_index=True)
    names = all_picked["FeatureName"].astype(str).unique()
    parsed = pd.DataFrame(
        [cpn.parse_descriptor_feature_column(c, cpn.KNOWN_FAMILY_TOKENS) for c in names],
        index=names,
    )
    parsed["feature"] = parsed["feature"].map(cpn.descriptor_identity)
    all_picked = all_picked.join(parsed[["feature", "sensor"]], on="FeatureName")
    group_id = str(group["group_id"])
    frames = []
    for col in ("feature", "sensor"):
        dedup = all_picked.dropna(subset=[col]).drop_duplicates(["fit_idx", "Fold", col])
        pct = dedup[col].value_counts().sort_index().mul(100.0 / n_folds)
        df = pct.rename_axis("unit_name").reset_index(name="fold_presence_pct")
        df.insert(0, "group_id", group_id)
        frames.append(df)
    return frames[0], frames[1]


def compute_split_half_spearman_rho(
    matrices_by_scope: Mapping[str, tuple[xr.DataArray, pd.DataFrame]], *, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Compute the 1,000-split child-disjoint stratified 50/50 split-half Spearman rho."""
    n_splits, seed = int(config["split_half"]["n_splits"]), int(config["split_half"]["seed"])
    prepared = []
    for scope in config["scopes"]:
        scores, meta = matrices_by_scope[str(scope)]
        selected = meta.query("analysis_mode == 'descriptor'")
        arr = scores.isel(analysis=selected.index.to_numpy()).to_numpy()
        keep = np.any(np.isfinite(arr), axis=0)
        y = np.asarray(scores.coords["y"], dtype=np.int8)[keep]
        cids = np.asarray(scores.coords["child_id"], dtype=np.int64)[keep]
        prepared.append((arr[:, keep], y, cids, selected["unit_name"].astype(str).to_numpy()))
    class_ids = [
        np.unique(np.concatenate([cids[y == cls] for _, y, cids, _ in prepared])) for cls in (1, 0)
    ]
    units, rhos = np.concatenate([u for *_, u in prepared]), np.empty(n_splits, dtype=float)
    for split_idx in range(n_splits):
        rng = np.random.default_rng(seed + split_idx)
        first_ids = np.concatenate(
            [ids[rng.permutation(len(ids))[: len(ids) // 2]] for ids in class_ids]
        )
        first_aucs, second_aucs = [], []
        for arr, y, cids, _ in prepared:
            in_first = np.isin(cids, first_ids)
            first_aucs.append(dsum.ranked_auc(arr[:, in_first], y[in_first]))
            second_aucs.append(dsum.ranked_auc(arr[:, ~in_first], y[~in_first]))
        scores_df = pd.DataFrame(
            {"first": np.concatenate(first_aucs), "second": np.concatenate(second_aucs)}
        )
        half_max = scores_df.groupby(units, sort=False).max()
        rhos[split_idx] = float(half_max["first"].corr(half_max["second"], method="spearman"))
    q50, q05, q95 = (float(v) for v in np.percentile(rhos, [50, 5, 95]))
    return {"n_splits": n_splits, "rho_median": q50, "rho_p05": q05, "rho_p95": q95}


def summarize_sensitivity(
    matrices_by_scope: Mapping[str, tuple[xr.DataArray, pd.DataFrame]],
    *,
    group: Mapping[str, Any],
    config: Mapping[str, Any],
    flip_cache: dict[tuple[str, ...], Any],
    plain_names: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Compute 1-45 vs 1-30 Hz and artefact-removal sensitivity rows for one cohort."""
    sens_cfg = config["sensitivity"]
    scope, group_id = str(sens_cfg["scope"]), str(group["group_id"])
    scores, meta = matrices_by_scope[scope]
    scores_arr, labels = scores.to_numpy(), np.asarray(scores.coords["y"], dtype=np.int8)
    scored = meta.assign(auc=dsum.ranked_auc(scores_arr, labels))
    slices = [
        (
            u,
            f"analysis_mode == {u['analysis_mode']!r} and unit_name == {u['unit_name']!r}",
            (scope,),
        )
        for u in sens_cfg["units"]
    ]
    pooled = pd.DataFrame(
        summarize_slices(
            matrices_by_scope, slices, group_id=group_id, config=config, flip_cache=flip_cache
        )
    )
    frame = pd.DataFrame(sens_cfg["units"]).merge(
        pooled[["analysis_mode", "unit_name", "chance_p95"]],
        on=["analysis_mode", "unit_name"],
        how="left",
    )
    frame.insert(0, "group_id", group_id)
    frame.insert(1, "cohort", str(group["cohort"]))
    frame.insert(2, "target", str(group["target"]))
    frame["cohort_max_n_pos"] = int((np.isfinite(scores_arr) & (labels == 1)).sum(axis=1).max())
    unit_idx = pd.MultiIndex.from_frame(frame[["analysis_mode", "unit_name"]])
    for suffix, variants in sens_cfg["variants"].items():
        sub = scored[scored["variant"].isin(variants)]
        max_auc = sub.groupby(["analysis_mode", "unit_name"])["auc"].max()
        frame[f"auc_{suffix}"] = max_auc.reindex(unit_idx).to_numpy(dtype=float)
    frame["diff_1_30_minus_1_45"] = frame["auc_1_30"] - frame["auc_1_45"]
    frame["diff_artefacts_minus_all_windows"] = (
        frame["auc_artefacts_removed"] - frame["auc_all_windows"]
    )
    frame["row_order"] = np.arange(len(frame), dtype=int)
    frame["display_label"] = [
        str(plain_names[u]) if m == "descriptor" else str(u)
        for m, u in zip(frame["analysis_mode"], frame["unit_name"], strict=True)
    ]
    return frame.to_dict("records")


def build_panel_tables(
    tables: Mapping[str, pd.DataFrame],
    *,
    catalog: pd.DataFrame,
    config: Mapping[str, Any],
) -> dict[str, pd.DataFrame]:
    """Build precomputed feature-panel, Spearman-rho, and electrode-panel tables."""
    fp_cfg = config["feature_panel"]
    desc = tables["unit_cross_scope_chance"].query("analysis_mode == 'descriptor'")
    above = desc.loc[desc["above_chance"].astype(bool)]
    shared = set.intersection(
        *(
            set(above.loc[above["cohort"] == str(c), "unit_name"])
            for c in fp_cfg["consistent_cohorts"]
        )
    )
    cat = catalog.assign(code_name=catalog["code_name"].astype(str)).set_index("code_name")
    consistent = [code for code in cat.index if code in shared]
    ff = tables["sfs10_feature_freq"]
    pool = ff.loc[
        (ff["group_id"] == str(fp_cfg["extra_pick_group"])) & (~ff["unit_name"].isin(shared))
    ]
    top_extra = set(
        pool.sort_values(["fold_presence_pct", "unit_name"], ascending=[False, True]).head(
            int(fp_cfg["extra_pick_count"])
        )["unit_name"]
    )
    selected = [*consistent, *(code for code in cat.index if code in top_extra)]
    sfs_ch = tables["flat_sfs10_chance"][["cohort", "target", "above_chance"]].rename(
        columns={"above_chance": "sfs10_above_chance"}
    )
    row_meta = pd.DataFrame(
        {
            "unit_name": selected,
            "row_order": np.arange(len(selected), dtype=int),
            "plain_name": cat.loc[selected, "plain_name"].astype(str).to_numpy(),
            "subfamily_code": cat.loc[selected, "subfamily_code"].astype(str).to_numpy(),
            "is_consistent": [code in shared for code in selected],
        }
    )
    feat_cols = ["group_id", "unit_name", "fold_presence_pct"]
    feature_panel = (
        desc[["group_id", "cohort", "target"]]
        .drop_duplicates()
        .merge(row_meta, how="cross")
        .merge(desc, on=["group_id", "cohort", "target", "unit_name"], how="left")
        .merge(ff[feat_cols], on=["group_id", "unit_name"], how="left")
        .merge(sfs_ch, on=["cohort", "target"], how="left")
        .sort_values(["group_id", "row_order"], kind="stable")
        .reset_index(drop=True)
    )

    corr = desc.pivot(index="unit_name", columns="group_id", values="highest_auc").corr("spearman")
    corr.index.name, corr.columns.name = "group_1", "group_2"
    spearman_rho = corr.stack().reset_index(name="spearman_rho")

    ch_order = {ch: idx for idx, ch in enumerate(BASIC_1020_CHANNELS)}
    cross_elec = (
        tables["unit_cross_scope_chance"]
        .query("analysis_mode == 'sensor'")
        .merge(tables["sfs10_electrode_freq"][feat_cols], on=["group_id", "unit_name"], how="left")
        .merge(sfs_ch, on=["cohort", "target"], how="left")
    )
    by_sc = tables["unit_by_scope_chance"].query("analysis_mode == 'sensor'")
    elec = pd.concat([cross_elec, by_sc], ignore_index=True)
    elec["channel_order"] = elec["unit_name"].astype(str).map(ch_order).astype(int)
    elec = elec.sort_values(["scope", "group_id", "channel_order"], kind="stable").reset_index(
        drop=True
    )
    for flag, col in (("is_highest_auc", "highest_auc"), ("is_highest_pick", "fold_presence_pct")):
        elec[flag] = False
        valid = elec.loc[elec[col].notna()]
        elec.loc[valid.groupby(["cohort", "target", "scope"], sort=False)[col].idxmax(), flag] = (
            True
        )
    return {
        "feature_panel_summary": feature_panel,
        "descriptor_spearman_rho": spearman_rho,
        "electrode_panel_summary": elec,
    }


def _run_group(task: tuple[Any, ...]) -> dict[str, Any]:
    group, fits_df, predictions_dir, results_root, config, catalog = task
    desc_to_sub = dict(zip(catalog["code_name"].astype(str), catalog["subfamily_code"].astype(str)))
    plain_names = dict(zip(catalog["code_name"].astype(str), catalog["plain_name"].astype(str)))
    group_id, parts = str(group["group_id"]), set(group["parts"])
    scopes, chance_cfg = [str(scope) for scope in config["scopes"]], config["chance"]
    cell_kw = {"cohort": group["cohort"], "target": group["target"], "kind": "descriptors"}
    matrices: dict[str, tuple[xr.DataArray, pd.DataFrame]] = {}
    for scope in scopes:
        cell = {"scope": scope, "matched": True, **cell_kw}
        sub = fits_df.loc[fits_df["status"] == "success"]
        for k, v in cell.items():
            sub = sub.loc[sub[k] == v]
        preds = load_cell_predictions(predictions_dir, **cell)
        raw_scores, raw_meta = dsum.build_score_matrix(
            sub, preds, matched=True, within_child_targets=()
        )
        keep = raw_meta["coverage_frac"].to_numpy(float) >= float(chance_cfg["coverage_fraction"])
        cleaned = dsum.drop_incomplete_pairs(
            raw_scores.isel(analysis=keep),
            require_balanced_labels=bool(chance_cfg["require_balanced_labels"]),
            max_dropped_pairs=int(chance_cfg["max_dropped_pairs"]),
        )
        matrices[scope] = (cleaned, raw_meta.loc[keep].reset_index(drop=True))
    flip_cache: dict[tuple[str, ...], Any] = {}
    outputs: dict[str, Any] = {}

    def _summarize(slices: Sequence[Any]) -> list[dict[str, Any]]:
        return summarize_slices(
            matrices, slices, group_id=group_id, config=config, flip_cache=flip_cache
        )

    all_meta = pd.concat([meta for _, meta in matrices.values()], ignore_index=True)
    unit_pairs = (
        all_meta.query("analysis_mode in ('descriptor', 'sensor')")[["analysis_mode", "unit_name"]]
        .dropna()
        .drop_duplicates()
        .sort_values(["analysis_mode", "unit_name"])
    )
    unit_slices, by_scope_slices = [], []
    for mode, unit in unit_pairs.itertuples(index=False):
        tag = {"analysis_mode": str(mode), "unit_name": str(unit)}
        query_text = f"analysis_mode == {str(mode)!r} and unit_name == {str(unit)!r}"
        unit_slices.append((tag, query_text, scopes))
        if mode == "sensor" and "by_scope" in parts:
            by_scope_slices.extend(
                (tag, query_text, (sc,)) for sc in config["scoped_sensor_scopes"]
            )
    outputs["unit_cross_scope_chance"] = _summarize(unit_slices)
    if by_scope_slices:
        outputs["unit_by_scope_chance"] = _summarize(by_scope_slices)

    if "kinds" in parts:
        kind_queries = {
            "all_features_flat": "selection_mode != 'sfs' and analysis_mode == 'flat'",
            "one_feature_group": "selection_mode != 'sfs' and analysis_mode == 'subfamily'",
            "one_feature_type": "selection_mode != 'sfs' and analysis_mode == 'descriptor'",
            "one_electrode": "selection_mode != 'sfs' and analysis_mode == 'sensor'",
            "automatic_selection": "selection_mode == 'sfs'",
        }
        outputs["analysis_kind_chance"] = _summarize(
            [({"analysis_kind": k}, q, scopes) for k, q in kind_queries.items()]
        )

    if "equal_footing" in parts:
        subfamilies = config["equal_footing_subfamilies"]
        sub_to_set = {str(sf): str(name) for name, sfs in subfamilies.items() for sf in sfs}
        for _, meta in matrices.values():
            # Descriptor rows leave subfamily NaN; map from catalog.
            sub_col = meta["subfamily"].fillna(meta["unit_name"].map(desc_to_sub))
            set_col = sub_col.map(sub_to_set).where(
                meta["analysis_mode"].isin(("subfamily", "descriptor")), ""
            )
            meta["equal_footing_set"] = np.where(
                meta["analysis_mode"] == "flat", "all_features", set_col
            )
        equal_slices = [
            ({"equal_footing_set": str(name)}, f"equal_footing_set == {str(name)!r}", (sc,))
            for sc in scopes
            for name in ("all_features", *subfamilies)
        ]
        outputs["equal_footing_chance"] = _summarize(equal_slices)

    if "sfs10" in parts:
        sfs_q = (
            "analysis_mode == 'flat' and selection_mode == 'sfs' and representation == 'recording'"
        )
        outputs["flat_sfs10_chance"] = _summarize([({"slice": "flat_sfs10"}, sfs_q, scopes)])
        outputs["sfs10_feature_freq"], outputs["sfs10_electrode_freq"] = summarize_sfs10_selections(
            fits_df, results_root, group=group, config=config
        )
    if "sensitivity" in parts:
        outputs["sensitivity_summary"] = summarize_sensitivity(
            matrices, group=group, config=config, flip_cache=flip_cache, plain_names=plain_names
        )
    if "split_half" in parts:
        outputs["split_half"] = compute_split_half_spearman_rho(matrices, config=config)
    return outputs


def build_attribution_outputs(
    config_path: str | Path,
    *,
    fits_parquet: str | Path,
    predictions_dir: str | Path,
    results_root: str | Path,
    output_dir: str | Path,
    n_jobs: int = 1,
) -> dict[str, Path]:
    """Compute and write all zero-ID attribution parquets and split-half JSON."""
    resolved = Path(config_path).expanduser().resolve()
    config, base_dir = load_yaml_config(resolved), resolved.parent
    catalog = dc.build_descriptor_catalog(
        (base_dir / config["descriptors_yaml"]).resolve(),
        catalog_cfg=load_yaml_config((base_dir / config["descriptor_catalog_table"]).resolve()),
        labels=load_yaml_config((base_dir / config["labels"]).resolve()),
    )
    fits_df = read_table(Path(fits_parquet).expanduser(), drop_all_empty=False)
    tasks = [
        (g, fits_df, Path(predictions_dir), Path(results_root), config, catalog)
        for g in config["groups"]
    ]
    results = run_task_batch(tasks, _run_group, max_workers=resolve_n_jobs(int(n_jobs)))
    names = (
        "analysis_kind_chance equal_footing_chance unit_cross_scope_chance "
        "flat_sfs10_chance unit_by_scope_chance sensitivity_summary"
    ).split()
    tables = {n: pd.DataFrame([r for res in results for r in res.get(n, [])]) for n in names}
    for freq_name in ("sfs10_feature_freq", "sfs10_electrode_freq"):
        tables[freq_name] = pd.concat(
            [res[freq_name] for res in results if freq_name in res], ignore_index=True
        )
    tables.update(build_panel_tables(tables, catalog=catalog, config=config))
    out_dir = Path(output_dir).expanduser().resolve()
    written = {n: write_table(df, out_dir / f"{n}.parquet") for n, df in tables.items()}
    split_half = next(res["split_half"] for res in results if "split_half" in res)
    written["split_half_rho"] = write_json(out_dir / "split_half_rho.json", split_half)
    return written


def cli(argv: Sequence[str] | None = None) -> dict[str, Path]:
    """Console entry point registered as ``eeg-attribution-summary``."""
    parser = argparse.ArgumentParser(description="Build attribution summary tables.")
    for opt in ("config", "fits-parquet", "predictions-dir", "results-root", "output-dir"):
        parser.add_argument(f"--{opt}", type=Path, required=True)
    parser.add_argument("--n-jobs", type=int, default=1)
    args = vars(parser.parse_args(argv))
    return build_attribution_outputs(args.pop("config"), **args)


if __name__ == "__main__":
    cli()
