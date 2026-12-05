#!/usr/bin/env python3
"""Count completed analysis runs against ``docs/analysis_runs.md``.

Run on a compute node (``sbatch``) or locally — never on a cluster login node.
``--archive-root`` points to ``<DATA_ROOT>/results``, mirroring ``<SCRATCH_ROOT>/results``.
Decoding model lists and expected counts are read from ``configs/analyses/decoding/*.yaml``;
the classical model list comes from ``child_level.yaml``'s ``embedding_models`` and must equal
``BASE_MODELS`` in ``cluster/15_submit_classical_decode.sh``. ``DIM_REDUCTION_EXPECTED`` (42
per unit) and ``MEDICATION_SCHEMES`` (9 schemes) must stay in sync with ``docs/analysis_runs.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import yaml
from coco_pipe.utils import slug

from eeg_adhd_epilepsy.utils.yaml import load_yaml_config

VARIANTS = ("base", "baserejected")
SECTIONS = ("dim_reduction", "classical", "foundation", "random_and_steeg", "child_level")
DIM_REDUCTION_EXPECTED = 42
DEFAULT_DECODING_CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "analyses" / "decoding"
MEDICATION_SCHEMES = frozenset(
    {
        (),
        ("epilepsy",),
        ("autism",),
        ("age_group",),
        ("sex",),
        ("age_group", "sex"),
        ("epilepsy", "age_group", "sex"),
        ("autism", "age_group", "sex"),
        ("epilepsy", "autism", "age_group", "sex"),
    }
)
SKIP_FIELDS = (
    "scope",
    "condition",
    "target",
    "analysis_mode",
    "unit_name",
    "model_key",
    "train_mode",
)
TSV_FIELDS = (
    "cohort_config",
    "unit_dir",
    "variant",
    "matched",
    "section",
    "done",
    "partial",
    "expected",
    "archived",
    "complete",
)


class Unit(NamedTuple):
    cohort_config: str
    unit_dir: str
    variant: str
    matched: bool


class RunGrid(NamedTuple):
    classical_models: frozenset[str]
    foundation_models: frozenset[str]
    random_models: frozenset[str]
    steeg_models: frozenset[str]
    expected_per_unit: dict[str, int]


def load_run_grid(decoding_configs: Path = DEFAULT_DECODING_CONFIGS) -> RunGrid:
    """Read decoding model lists and expected run counts from ``configs/analyses/decoding``."""
    child_cfg = load_yaml_config(decoding_configs / "child_level.yaml")
    classical = frozenset(str(m) for m in child_cfg["embedding_models"])
    foundation = frozenset(
        str(m["model_key"])
        for m in load_yaml_config(decoding_configs / "foundation.yaml")["models"]
    )
    random_m = frozenset(
        str(m["model_key"])
        for m in load_yaml_config(decoding_configs / "random_weights.yaml")["models"]
    )
    steeg = frozenset(
        str(m["model_key"])
        for m in load_yaml_config(decoding_configs / "steegformer.yaml")["models"]
    )
    expected = {
        "dim_reduction": DIM_REDUCTION_EXPECTED,
        "classical": 1 + 2 + 2 * len(classical),
        "foundation": len(foundation),
        "random_and_steeg": len(random_m) + len(steeg),
        "child_level": 1,
    }
    return RunGrid(classical, foundation, random_m, steeg, expected)


def load_units(cohorts_root: Path) -> tuple[list[Unit], list[tuple[str, str]]]:
    """Return all ``cohort x variant x matching`` units and the pooled configs."""
    units: list[Unit] = []
    pooled: list[tuple[str, str]] = []
    for path in sorted(Path(cohorts_root).rglob("*.yaml")):
        rel = path.relative_to(cohorts_root)
        if rel.parts[0] == "checks":
            continue
        dataset = slug(load_yaml_config(path)["dataset_name"])
        if rel.parts[:2] == ("medicated_adhd_vs_controls", "pooled"):
            pooled.append((rel.as_posix(), dataset))
        for variant in VARIANTS:
            for matched in (False, True):
                unit_dir = slug(f"{dataset}_matched") if matched else dataset
                units.append(Unit(rel.as_posix(), unit_dir, variant, matched))
    return units, pooled


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return load_yaml_config(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"Warning: could not read {path}: {exc}", file=sys.stderr)
        return {}


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"Warning: could not read {path}: {exc}", file=sys.stderr)
        return {}
    if not isinstance(data, dict):
        print(f"Warning: expected JSON object in {path}", file=sys.stderr)
        return {}
    return data


def _matches_commit(run_dir: Path, expected_commit: str | None) -> bool:
    if not expected_commit:
        return True
    prov = _read_json(run_dir / "runs" / "run_summary.json").get("provenance")
    return isinstance(prov, dict) and str(prov.get("git_hash") or "").startswith(expected_commit)


def _skipped_units(run_dir: Path) -> list[tuple[str, str]]:
    """Return ``(unit, reason)`` entries recorded under ``skipped`` in ``run_summary.json``."""
    items = _read_json(run_dir / "runs" / "run_summary.json").get("skipped")
    if not isinstance(items, list):
        return []
    out: list[tuple[str, str]] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        parts = [str(entry[k]) for k in SKIP_FIELDS if entry.get(k)]
        name = "/".join(parts) if parts else "<unknown>"
        out.append((name, str(entry.get("reason") or "unknown")))
    return out


def _classify_decoding(run_dir: Path, grid: RunGrid) -> tuple[str, str] | None:
    """Classify a decoding run directory into ``(section, key)``."""
    name = run_dir.name
    if name.startswith("metadata_cfg-"):
        return ("classical", "metadata:recording")
    cfg = _read_yaml(run_dir / "config_used.yaml")
    rep = str(cfg.get("representation", ""))
    if name.startswith("descriptors_cfg-") and rep in {"epoch", "recording"}:
        return ("classical", f"descriptors:{rep}")
    if name.startswith("foundation_embeddings_cfg-"):
        model_key = str(cfg.get("embedding_model_key", ""))
        if model_key in grid.classical_models and rep in {"epoch", "recording"}:
            return ("classical", f"emb:{model_key}:{rep}")
        return None
    if not name.startswith("foundation_cfg-") or cfg.get("pooled_only"):
        return None
    models = cfg.get("models")
    if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], dict):
        return None
    model = models[0]
    model_key = str(model.get("model_key", ""))
    modes = {str(m) for m in (cfg.get("train_modes") or [])}
    kwargs = model.get("backend_kwargs")
    pretrained = kwargs.get("pretrained", True) if isinstance(kwargs, dict) else True
    if (
        model_key in grid.foundation_models
        and modes == {"full", "lora"}
        and pretrained is not False
    ):
        return ("foundation", model_key)
    if model_key in grid.random_models and pretrained is False:
        return ("random_and_steeg", model_key)
    if model_key in grid.steeg_models and modes == {"full", "lora"} and pretrained is not False:
        return ("random_and_steeg", model_key)
    return None


def _row(
    unit: Unit,
    section: str,
    done: int,
    expected: int,
    partial: int = 0,
    archived: int = 0,
    check_archive: bool = False,
) -> dict[str, Any]:
    complete = done >= expected and (not check_archive or archived >= expected)
    return {
        **unit._asdict(),
        "matched": int(unit.matched),
        "section": section,
        "done": done,
        "partial": partial,
        "expected": expected,
        "archived": archived,
        "complete": int(complete),
    }


def _dim_reduction_row(
    unit: Unit, results_root: Path | None, archive_root: Path | None, expected: int
) -> dict[str, Any]:
    scratch: set[str] = set()
    done: set[str] = set()
    if results_root is not None:
        dim_dir = results_root / f"dim_reduction_{unit.variant}" / unit.unit_dir
        if dim_dir.is_dir():
            for run_dir in dim_dir.iterdir():
                if run_dir.is_dir():
                    scratch.add(run_dir.name)
                    if (run_dir / "_RUN_SUCCESS").is_file():
                        done.add(run_dir.name)
    archived: set[str] = set()
    if archive_root is not None:
        arch_dir = archive_root / f"dim_reduction_{unit.variant}" / unit.unit_dir
        if arch_dir.is_dir():
            for path in arch_dir.glob("*.tar.zst"):
                if path.is_file() and not path.name.startswith("."):
                    archived.add(path.name.removesuffix(".tar.zst"))
    done |= archived - scratch
    return _row(
        unit,
        "dim_reduction",
        len(done),
        expected,
        archived=len(done & archived),
        check_archive=archive_root is not None,
    )


def inspect_unit(
    unit: Unit,
    results_root: Path | None,
    grid: RunGrid,
    archive_root: Path | None = None,
    expected_commit: str | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, list[tuple[str, str]]]]]:
    """Count all unit-level sections and collect skipped units from ``_PARTIAL`` runs."""
    check_arch = archive_root is not None
    rows = [
        _dim_reduction_row(
            unit, results_root, archive_root, grid.expected_per_unit["dim_reduction"]
        )
    ]
    dec_sections = ("classical", "foundation", "random_and_steeg")
    done: dict[str, set[str]] = {sec: set() for sec in dec_sections}
    partial: dict[str, dict[str, list[tuple[str, list[tuple[str, str]]]]]] = {
        sec: {} for sec in dec_sections
    }
    archived: dict[str, set[str]] = {sec: set() for sec in dec_sections}
    child_done = 0
    child_arch = 0

    if results_root is not None:
        dec_dir = results_root / f"decoding_{unit.variant}" / unit.unit_dir
        if dec_dir.is_dir():
            for run_dir in sorted(dec_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                rel = f"decoding_{unit.variant}/{unit.unit_dir}/{run_dir.name}"
                has_arch = check_arch and (archive_root / f"{rel}.tar.zst").is_file()
                if run_dir.name.startswith("child_level_cfg-"):
                    ready = (run_dir / "summary.json").is_file() and (
                        run_dir / "runs" / "sweep_runs.json"
                    ).is_file()
                    if ready and _matches_commit(run_dir, expected_commit):
                        child_done, child_arch = 1, int(has_arch)
                    continue
                classified = _classify_decoding(run_dir, grid)
                if classified is None or not _matches_commit(run_dir, expected_commit):
                    continue
                sec, key = classified
                if (run_dir / "_SUCCESS").is_file():
                    done[sec].add(key)
                    if has_arch:
                        archived[sec].add(key)
                elif (run_dir / "_PARTIAL").is_file():
                    partial[sec].setdefault(key, []).append((rel, _skipped_units(run_dir)))

    partial_reports: list[tuple[str, str, list[tuple[str, str]]]] = []
    for sec in dec_sections:
        rem = {k: v for k, v in partial[sec].items() if k not in done[sec]}
        for entries in rem.values():
            for rel, skipped in entries:
                partial_reports.append((sec, rel, skipped))
        exp = grid.expected_per_unit[sec]
        rows.append(_row(unit, sec, len(done[sec]), exp, len(rem), len(archived[sec]), check_arch))
    rows.append(_row(unit, "child_level", child_done, 1, 0, child_arch, check_arch))
    return rows, partial_reports


def inspect_medication_contrasts(
    pooled_cohorts: Sequence[tuple[str, str]], results_root: Path | None
) -> list[dict[str, Any]]:
    """Count completed ``medication_contrast_cfg-*`` runs across pooled cohorts x variants."""
    rows: list[dict[str, Any]] = []
    expected = len(MEDICATION_SCHEMES)
    for cohort_config, dataset in pooled_cohorts:
        for variant in VARIANTS:
            found: set[tuple[str, ...]] = set()
            if results_root is not None:
                cohort_dir = results_root / f"decoding_{variant}" / dataset
                if cohort_dir.is_dir():
                    for run_dir in cohort_dir.glob("medication_contrast_cfg-*"):
                        matched_on = _read_json(run_dir / "summary.json").get("matched_on")
                        if isinstance(matched_on, list):
                            scheme = tuple(str(x) for x in matched_on)
                            if scheme in MEDICATION_SCHEMES:
                                found.add(scheme)
            rows.append(
                _row(
                    Unit(cohort_config, dataset, variant, False),
                    "medication_contrast",
                    len(found),
                    expected,
                )
            )
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohorts-root", type=Path, default=Path("configs/cohorts"))
    parser.add_argument("--decoding-configs", type=Path, default=DEFAULT_DECODING_CONFIGS)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--archive-root", type=Path, default=None)
    parser.add_argument("--expected-commit", type=str, default=None)
    parser.add_argument("--write-list", type=Path, default=None)
    args = parser.parse_args(argv)

    cohorts_root = args.cohorts_root.expanduser()
    if not cohorts_root.is_dir():
        parser.error(f"Cohorts directory not found: {cohorts_root}")
    results_root = args.results_root.expanduser() if args.results_root else None
    archive_root = args.archive_root.expanduser() if args.archive_root else None
    grid = load_run_grid(args.decoding_configs.expanduser())

    units, pooled = load_units(cohorts_root)
    tsv_rows: list[dict[str, Any]] = []
    partial_reports: list[tuple[str, str, list[tuple[str, str]]]] = []
    for unit in units:
        unit_rows, partials = inspect_unit(
            unit, results_root, grid, archive_root, args.expected_commit
        )
        tsv_rows.extend(unit_rows)
        partial_reports.extend(partials)
    med_rows = inspect_medication_contrasts(pooled, results_root)
    tsv_rows.extend(med_rows)

    print(f"Grid: {len(units) // 4} cohorts x 2 variants x 2 matchings = {len(units)} units")
    n_schemes = len(MEDICATION_SCHEMES)
    print(
        f"Medication contrasts: {len(pooled)} pooled x {n_schemes} schemes"
        f" x 2 variants = {len(med_rows) * n_schemes} runs\n"
    )
    header = (
        f"{'Section':20s} {'Units Done':>12s} {'Runs Done':>16s} {'Partial':>8s} {'Archived':>10s}"
    )
    print(header)
    print("-" * len(header))
    for sec in (*SECTIONS, "medication_contrast"):
        sec_rows = [row for row in tsv_rows if row["section"] == sec]
        u_done = sum(row["complete"] for row in sec_rows)
        r_done = sum(row["done"] for row in sec_rows)
        r_exp = sum(row["expected"] for row in sec_rows)
        r_part = sum(row["partial"] for row in sec_rows)
        show_arch = archive_root is not None and sec != "medication_contrast"
        arch = str(sum(row["archived"] for row in sec_rows)) if show_arch else "-"
        print(
            f"{sec:20s} {f'{u_done}/{len(sec_rows)}':>12s} "
            f"{f'{r_done}/{r_exp}':>16s} {r_part:>8d} {arch:>10s}"
        )

    if partial_reports:
        print("\nPartial runs:")
        for sec, rel, skipped in partial_reports:
            print(f"  [{sec}] {rel}")
            if not skipped:
                print("    - (no skipped units recorded)")
            for unit_name, reason in skipped:
                print(f"    - {unit_name}: {reason}")

    if args.write_list is not None:
        out = args.write_list.expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=TSV_FIELDS, delimiter="\t")
            writer.writeheader()
            writer.writerows(tsv_rows)
        print(f"\nWrote {len(tsv_rows)} rows to {out}")


if __name__ == "__main__":
    main()
