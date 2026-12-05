import csv
import json
from pathlib import Path

import yaml

from eeg_adhd_epilepsy.analysis import count_runs


def _write_run(
    run_dir: Path, *, marker: str, git_hash: str, config: dict | None = None, skipped=None
):
    run_dir.mkdir(parents=True)
    (run_dir / marker).write_text("")
    if config is not None:
        (run_dir / "config_used.yaml").write_text(yaml.safe_dump(config))
    runs = run_dir / "runs"
    runs.mkdir()
    summary = {"provenance": {"git_hash": git_hash}}
    if skipped is not None:
        summary["skipped"] = skipped
    (runs / "run_summary.json").write_text(json.dumps(summary))


def test_count_runs_counts_success_lists_partial_skips_and_ignores_wrong_commit(tmp_path, capsys):
    cohorts = tmp_path / "cohorts" / "medicated_adhd_vs_controls" / "pooled"
    cohorts.mkdir(parents=True)
    (cohorts / "adhd.yaml").write_text(yaml.safe_dump({"dataset_name": "adhd"}))

    unit_root = tmp_path / "results" / "decoding_base" / "adhd"
    _write_run(unit_root / "metadata_cfg-ok", marker="_SUCCESS", git_hash="abc1234deadbeef")
    _write_run(
        unit_root / "descriptors_cfg-part",
        marker="_PARTIAL",
        git_hash="abc1234deadbeef",
        config={"representation": "recording"},
        skipped=[
            {
                "scope": "EO_baseline",
                "target": "adhd",
                "analysis_mode": "sensor",
                "unit_name": "Fz",
                "reason": "ValueError: too few samples",
            }
        ],
    )
    _write_run(
        unit_root / "descriptors_cfg-old",
        marker="_SUCCESS",
        git_hash="9999999deadbeef",
        config={"representation": "epoch"},
    )

    tsv = tmp_path / "runs.tsv"
    count_runs.main(
        [
            "--cohorts-root",
            str(tmp_path / "cohorts"),
            "--results-root",
            str(tmp_path / "results"),
            "--expected-commit",
            "abc1234",
            "--write-list",
            str(tsv),
        ]
    )

    out = capsys.readouterr().out
    assert "decoding_base/adhd/descriptors_cfg-part" in out
    assert "EO_baseline/adhd/sensor/Fz: ValueError: too few samples" in out

    with tsv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    classical = next(
        row
        for row in rows
        if row["section"] == "classical" and row["variant"] == "base" and row["matched"] == "0"
    )
    assert classical["done"] == "1"
    assert classical["partial"] == "1"
    assert classical["expected"] == "15"
    assert classical["complete"] == "0"
