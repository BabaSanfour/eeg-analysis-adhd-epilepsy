"""Feature-type, electrode, SFS-10, Spearman, and sensitivity attribution summaries."""

from __future__ import annotations

import argparse
from collections import Counter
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
from scipy.stats import spearmanr

from eeg_adhd_epilepsy.analysis import decoding_summary as dsum
from eeg_adhd_epilepsy.analysis import descriptor_catalog as dc
from eeg_adhd_epilepsy.utils.artifacts import write_table
from eeg_adhd_epilepsy.utils.yaml import load_yaml_config


def _clean_matched(
    scores: xr.DataArray,
    metadata: pd.DataFrame,
    chance_kwargs: Mapping[str, Any],
    extra_mask: np.ndarray | None = None,
) -> tuple[xr.DataArray, pd.DataFrame, np.ndarray]:
    keep = metadata["coverage_frac"].to_numpy(float) >= float(chance_kwargs["coverage_fraction"])
    if extra_mask is not None:
        keep = keep & np.asarray(extra_mask, dtype=bool)
    max_pairs = int(chance_kwargs["max_dropped_pairs"])
    cleaned = dsum.drop_incomplete_pairs(
        scores.isel(analysis=keep), require_balanced_labels=True, max_dropped_pairs=max_pairs
    )
    return cleaned, metadata.loc[keep].reset_index(drop=True), keep


def summarize_slices(
    matrices_by_scope: Mapping[str, tuple[xr.DataArray, pd.DataFrame]],
    tasks: Sequence[tuple[dict[str, Any], Mapping[str, np.ndarray], Sequence[str]]],
    *,
    group_id: str,
    config: Mapping[str, Any],
    flip_cache: dict[tuple[str, ...], Any] | None = None,
) -> list[dict[str, Any]]:
    """Run ``summarize_chance`` over slices using whole-cohort matched flips."""
    chance_kwargs = dict(config["chance"])
    flips_by_scope = {} if flip_cache is None else flip_cache
    cleaned_by_scope: dict[str, xr.DataArray] = {}
    valid_by_scope: dict[str, np.ndarray] = {}
    for scope, (scores, metadata) in matrices_by_scope.items():
        cleaned, _, cov_mask = _clean_matched(scores, metadata, chance_kwargs)
        cleaned_by_scope[scope] = cleaned
        finite_auc = np.zeros(len(metadata), dtype=bool)
        labels = np.asarray(cleaned.coords["y"], dtype=np.int8)
        finite_auc[cov_mask] = np.isfinite(dsum._matrix_aucs(cleaned.to_numpy(), labels))
        valid_by_scope[scope] = finite_auc

    rows: list[dict[str, Any]] = []
    n_shuffles, seed = int(chance_kwargs["n_shuffles"]), int(chance_kwargs["seed"])
    for tag, masks, scopes in tasks:
        scope_key = tuple(str(scope) for scope in scopes)
        if scope_key not in flips_by_scope:
            datasets = [cleaned_by_scope[s] for s in scope_key if s in cleaned_by_scope]
            flips_by_scope[scope_key] = dsum.draw_matched_flips(
                datasets, n_shuffles=n_shuffles, seed=seed
            )
        valid_scopes = [s for s in scope_key if s in masks and np.any(masks[s] & valid_by_scope[s])]
        if not valid_scopes:
            continue
        sliced = {}
        for scope in valid_scopes:
            scores, metadata = matrices_by_scope[scope]
            sliced[scope] = (scores.isel(analysis=masks[scope]), metadata.loc[masks[scope]])
        flips = flips_by_scope[scope_key]
        chance = dsum.summarize_chance(
            sliced, required_scopes=valid_scopes, matched_flips=flips, **chance_kwargs
        )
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
    query = (
        "matched and kind == 'descriptors' and representation == 'recording' "
        "and status == 'success' and analysis_mode == 'flat' and selection_mode == 'sfs' "
        f"and cohort == {str(group['cohort'])!r} and target == {str(group['target'])!r}"
    )
    sweeps: dict[Path, Any] = {}
    root = Path(results_root).expanduser()
    feature_counts: Counter[str] = Counter()
    electrode_counts: Counter[str] = Counter()
    n_folds = 0
    for _, fit_row in fits_df[fits_df["scope"].isin(config["scopes"])].query(query).iterrows():
        variant, _, cohort_name, run_name, raw_fit = str(fit_row["fit"]).split("__", 4)
        run_dir = root / str(config["variants"][variant]) / f"{cohort_name}_matched" / run_name
        result = sweeps.setdefault(run_dir, read_sweep(run_dir)).result(raw_fit)
        selected_table = result.get_selected_features(str(fit_row["model"]))
        for _, fold_group in selected_table.groupby("Fold", sort=True):
            picked = fold_group.loc[fold_group["Selected"].astype(bool), "FeatureName"]
            parsed = [
                cpn.parse_descriptor_feature_column(str(c), cpn.KNOWN_FAMILY_TOKENS) for c in picked
            ]
            feature_counts.update({cpn.descriptor_identity(item["feature"]) for item in parsed})
            sensors = {str(item["sensor"]) for item in parsed if pd.notna(item["sensor"])}
            electrode_counts.update(sensors)
            n_folds += 1
    group_id, cols = str(group["group_id"]), ["group_id", "unit_name", "fold_presence_pct"]
    frames = []
    for counts in (feature_counts, electrode_counts):
        records = [(group_id, unit, 100.0 * cnt / n_folds) for unit, cnt in sorted(counts.items())]
        frames.append(pd.DataFrame(records, columns=cols))
    return frames[0], frames[1]


def compute_split_half_spearman_rho(
    matrices_by_scope: Mapping[str, tuple[xr.DataArray, pd.DataFrame]], *, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Compute the 1,000-split child-disjoint stratified 50/50 split-half Spearman rho."""
    split_cfg, chance_kwargs = config["split_half"], config["chance"]
    n_splits, seed = int(split_cfg["n_splits"]), int(split_cfg["seed"])
    prepared = []
    for scope in config["scopes"]:
        scores, metadata = matrices_by_scope[str(scope)]
        desc_mask = (metadata["analysis_mode"] == "descriptor").to_numpy(dtype=bool)
        cleaned, kept_meta, _ = _clean_matched(scores, metadata, chance_kwargs, desc_mask)
        y = np.asarray(cleaned.coords["y"], dtype=np.int8)
        cids = np.asarray(cleaned.coords["child_id"], dtype=np.int64)
        prepared.append(
            (np.asarray(cleaned, dtype=float), y, cids, kept_meta["unit_name"].astype(str))
        )
    pos_ids = np.unique(np.concatenate([cids[y == 1] for _, y, cids, _ in prepared]))
    neg_ids = np.unique(np.concatenate([cids[y == 0] for _, y, cids, _ in prepared]))
    unit_names = np.array(sorted({unit for *_, units in prepared for unit in units}))
    n_pos, n_neg, n_units = len(pos_ids), len(neg_ids), len(unit_names)
    indexed = []
    for scores_arr, labels, child_ids, units in prepared:
        pos_idx, neg_idx = (
            np.searchsorted(pos_ids, child_ids),
            n_pos + np.searchsorted(neg_ids, child_ids),
        )
        child_idx = np.where(labels == 1, pos_idx, neg_idx)
        indexed.append((scores_arr, labels, child_idx, np.searchsorted(unit_names, units)))
    rhos = np.full(n_splits, np.nan)
    for split_idx in range(n_splits):
        rng = np.random.default_rng(seed + split_idx)
        in_first = np.zeros(n_pos + n_neg, dtype=bool)
        in_first[rng.permutation(n_pos)[: n_pos // 2]] = True
        in_first[n_pos + rng.permutation(n_neg)[: n_neg // 2]] = True
        max_first, max_second = np.full((2, n_units), -np.inf)
        for scores_arr, labels, child_idx, unit_idx in indexed:
            first_mask = in_first[child_idx]
            for half_max, mask in ((max_first, first_mask), (max_second, ~first_mask)):
                aucs = dsum.ranked_auc(scores_arr[:, mask], labels[mask])
                np.maximum.at(half_max, unit_idx, np.where(np.isfinite(aucs), aucs, -np.inf))
        both = np.isfinite(max_first) & np.isfinite(max_second)
        if int(both.sum()) >= 3:
            rhos[split_idx] = float(spearmanr(max_first[both], max_second[both]).statistic)
    q50, q05, q95 = (float(v) for v in np.percentile(rhos[np.isfinite(rhos)], [50, 5, 95]))
    return {"n_splits": n_splits, "rho_median": q50, "rho_p05": q05, "rho_p95": q95}


def summarize_sensitivity(
    matrices_by_scope: Mapping[str, tuple[xr.DataArray, pd.DataFrame]],
    *,
    group: Mapping[str, Any],
    config: Mapping[str, Any],
    flip_cache: dict[tuple[str, ...], Any],
) -> list[dict[str, Any]]:
    """Compute 1-45 vs 1-30 Hz and artefact-removal sensitivity rows for one cohort."""
    sens_cfg = config["sensitivity"]
    scope, group_id = str(sens_cfg["scope"]), str(group["group_id"])
    scores, metadata = matrices_by_scope[scope]
    finite_rows = np.any(np.isfinite(scores.to_numpy()), axis=1)
    cleaned, kept_meta, _ = _clean_matched(scores, metadata, config["chance"], finite_rows)
    scores_arr, labels = cleaned.to_numpy(), np.asarray(cleaned.coords["y"], dtype=np.int8)
    observed_aucs = dsum._matrix_aucs(scores_arr, labels)
    finite_aucs = np.isfinite(observed_aucs)
    max_n_pos = int((np.isfinite(scores_arr) & (labels == 1)).sum(axis=1).max())
    variant_masks = {
        suffix: kept_meta["variant"].astype(str).isin(variants).to_numpy(dtype=bool)
        for suffix, variants in sens_cfg["variants"].items()
    }
    mode_col, name_col = kept_meta["analysis_mode"].astype(str), kept_meta["unit_name"].astype(str)
    units_and_masks, tasks = [], []
    for unit in sens_cfg["units"]:
        mode, unit_name = str(unit["analysis_mode"]), str(unit["unit_name"])
        mask = ((mode_col == mode) & (name_col == unit_name)).to_numpy(dtype=bool)
        units_and_masks.append((mode, unit_name, mask))
        tasks.append(({"analysis_mode": mode, "unit_name": unit_name}, {scope: mask}, (scope,)))
    pooled_map = {scope: (cleaned, kept_meta)}
    pooled = summarize_slices(
        pooled_map, tasks, group_id=group_id, config=config, flip_cache=flip_cache
    )
    chance_map = {(r["analysis_mode"], r["unit_name"]): float(r["chance_p95"]) for r in pooled}
    cohort, target = str(group["cohort"]), str(group["target"])
    rows: list[dict[str, Any]] = []
    for mode, unit_name, mask in units_and_masks:
        aucs = {}
        for suffix, vmask in variant_masks.items():
            valid = mask & vmask & finite_aucs
            val = float(np.nanmax(observed_aucs[valid])) if np.any(valid) else float("nan")
            aucs[f"auc_{suffix}"] = val
        diff_artefact = aucs["auc_artefacts_removed"] - aucs["auc_all_windows"]
        rows.append(
            {
                "group_id": group_id,
                "cohort": cohort,
                "target": target,
                "analysis_mode": mode,
                "unit_name": unit_name,
                "cohort_max_n_pos": max_n_pos,
                "chance_p95": chance_map.get((mode, unit_name), float("nan")),
                **aucs,
                "diff_1_30_minus_1_45": aucs["auc_1_30"] - aucs["auc_1_45"],
                "diff_artefacts_minus_all_windows": diff_artefact,
            }
        )
    return rows


def _run_group(task: tuple[Any, ...]) -> dict[str, Any]:
    group, fits_df, predictions_dir, results_root, config, descriptor_to_subfamily = task
    group_id, parts = str(group["group_id"]), set(group["parts"])
    scopes = [str(scope) for scope in config["scopes"]]
    cell_kw = {"cohort": group["cohort"], "target": group["target"], "kind": "descriptors"}
    matrices = {
        sc: dsum.load_cell_score_matrix(fits_df, predictions_dir, scope=sc, matched=True, **cell_kw)
        for sc in scopes
    }
    meta_by_scope = {scope: matrices[scope][1] for scope in scopes}
    flip_cache: dict[tuple[str, ...], Any] = {}
    outputs: dict[str, Any] = {}

    def _summarize(tasks: Sequence[Any]) -> list[dict[str, Any]]:
        return summarize_slices(
            matrices, tasks, group_id=group_id, config=config, flip_cache=flip_cache
        )

    def _scope_masks(expr: str) -> dict[str, np.ndarray]:
        return {sc: m.eval(expr).to_numpy(dtype=bool) for sc, m in meta_by_scope.items()}

    all_meta = pd.concat(meta_by_scope.values(), ignore_index=True)
    unit_tasks, by_scope_tasks = [], []
    for mode in ("descriptor", "sensor"):
        mode_units = all_meta.loc[all_meta["analysis_mode"] == mode, "unit_name"].dropna().unique()
        for unit in sorted(map(str, mode_units)):
            tag = {"analysis_mode": mode, "unit_name": unit}
            masks = {
                sc: ((m["analysis_mode"] == mode) & (m["unit_name"] == unit)).to_numpy(bool)
                for sc, m in meta_by_scope.items()
            }
            unit_tasks.append((tag, masks, scopes))
            if mode == "sensor" and "by_scope" in parts:
                for sc in config["scoped_sensor_scopes"]:
                    by_scope_tasks.append((tag, {sc: masks[sc]}, (sc,)))
    outputs["unit_cross_scope_chance"] = _summarize(unit_tasks)
    if by_scope_tasks:
        outputs["unit_by_scope_chance"] = _summarize(by_scope_tasks)

    if "kinds" in parts:
        kind_queries = {
            "all_features_flat": "selection_mode != 'sfs' and analysis_mode == 'flat'",
            "one_feature_group": "selection_mode != 'sfs' and analysis_mode == 'subfamily'",
            "one_feature_type": "selection_mode != 'sfs' and analysis_mode == 'descriptor'",
            "one_electrode": "selection_mode != 'sfs' and analysis_mode == 'sensor'",
            "automatic_selection": "selection_mode == 'sfs'",
        }
        kind_tasks = [
            ({"analysis_kind": k}, _scope_masks(q), scopes) for k, q in kind_queries.items()
        ]
        outputs["analysis_kind_chance"] = _summarize(kind_tasks)

    if "equal_footing" in parts:
        subfamilies = config["equal_footing_subfamilies"]
        subfamily_to_set = {str(sf): str(name) for name, sfs in subfamilies.items() for sf in sfs}
        equal_tasks = []
        for scope, metadata in meta_by_scope.items():
            modes = metadata["analysis_mode"].astype(str)
            sub_col = metadata["subfamily"].fillna(
                metadata["unit_name"].map(descriptor_to_subfamily)
            )
            mapped = sub_col.map(subfamily_to_set).where(
                modes.isin(("subfamily", "descriptor")), ""
            )
            for set_name in ("all_features", *subfamilies):
                mask = (modes == "flat") if set_name == "all_features" else (mapped == set_name)
                equal_tasks.append(
                    ({"equal_footing_set": str(set_name)}, {scope: mask.to_numpy()}, (scope,))
                )
        outputs["equal_footing_chance"] = _summarize(equal_tasks)

    if "sfs10" in parts:
        q = "analysis_mode == 'flat' and selection_mode == 'sfs' and representation == 'recording'"
        sfs_task = ({"slice": "flat_sfs10"}, _scope_masks(q), scopes)
        outputs["flat_sfs10_chance"] = _summarize([sfs_task])
        outputs["sfs_fe"] = summarize_sfs10_selections(
            fits_df, results_root, group=group, config=config
        )
    if "sensitivity" in parts:
        outputs["sensitivity_summary"] = summarize_sensitivity(
            matrices, group=group, config=config, flip_cache=flip_cache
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
    resolved_config = Path(config_path).expanduser().resolve()
    config, base_dir = load_yaml_config(resolved_config), resolved_config.parent
    catalog = dc.build_descriptor_catalog(
        (base_dir / config["descriptors_yaml"]).resolve(),
        catalog_cfg=load_yaml_config((base_dir / config["descriptor_catalog_table"]).resolve()),
        labels=load_yaml_config((base_dir / config["labels"]).resolve()),
    )
    desc_to_sub = dict(zip(catalog["code_name"].astype(str), catalog["subfamily_code"].astype(str)))
    fits_df = read_table(Path(fits_parquet).expanduser(), drop_all_empty=False)
    tasks = [
        (g, fits_df, Path(predictions_dir), Path(results_root), config, desc_to_sub)
        for g in config["groups"]
    ]
    group_results = run_task_batch(tasks, _run_group, max_workers=resolve_n_jobs(int(n_jobs)))
    names = (
        "analysis_kind_chance equal_footing_chance unit_cross_scope_chance "
        "flat_sfs10_chance unit_by_scope_chance sensitivity_summary"
    ).split()
    tables = {n: pd.DataFrame([r for res in group_results for r in res.get(n, [])]) for n in names}
    sfs_pairs = [res["sfs_fe"] for res in group_results if "sfs_fe" in res]
    tables["sfs10_feature_freq"] = pd.concat([pair[0] for pair in sfs_pairs], ignore_index=True)
    tables["sfs10_electrode_freq"] = pd.concat([pair[1] for pair in sfs_pairs], ignore_index=True)

    desc_df = tables["unit_cross_scope_chance"].query("analysis_mode == 'descriptor'")
    pivoted = desc_df.pivot(index="unit_name", columns="group_id", values="highest_auc")
    valid_mask = pivoted.notna().astype(int)
    corr, counts = pivoted.corr(method="spearman", min_periods=3), valid_mask.T @ valid_mask
    spearman_rows = []
    for matrix_set, group_ids in config["spearman_matrix_sets"].items():
        for row_idx in range(1, len(group_ids)):
            for col_idx in range(row_idx):
                g1, g2 = group_ids[row_idx], group_ids[col_idx]
                row = (str(matrix_set), g1, g2, float(corr.loc[g1, g2]), int(counts.loc[g1, g2]))
                spearman_rows.append(row)
    cols = ["matrix_set", "group_1", "group_2", "spearman_rho", "n_units"]
    tables["spearman_rho"] = pd.DataFrame(spearman_rows, columns=cols)
    out_dir = Path(output_dir).expanduser().resolve()
    written = {n: write_table(df, out_dir / f"{n}.parquet") for n, df in tables.items()}
    split_half = next(res["split_half"] for res in group_results if "split_half" in res)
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
