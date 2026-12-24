import pandas as pd

from eeg_adhd_epilepsy.analysis.decoding_extract import OUT_COLS, extract_decoding_runs


def test_extract_keeps_pair_child_and_cell_paths(tmp_path):
    (cfg := tmp_path / "c.yaml").write_text("variants:\n  base: b\nkinds: [descriptors]\n")
    vals = "f1 EC adhd flat all baseline all_dimensions logreg success".split()
    rec = pd.DataFrame([vals], columns=OUT_COLS[5:14]).to_json(orient="records")
    for d, id_cols, pair in (
        (tmp_path / "r/b/g1_matched/descriptors_cfg-1", "Group_id match_pair", "p1"),
        (tmp_path / "r/b/g1/descriptors_cfg-2", "group_id Group", "other"),
    ):
        (d / "runs").mkdir(parents=True)
        (d / "runs/sweep_runs.json").write_text(rec)
        (d / "config_used.yaml").write_text("representation: epoch\n")
        (d / "_SUCCESS").touch()
        cols = f"fit Model {id_cols} inference_unit y_true y_proba_0 y_proba_1".split()
        row = [["f1", "logreg", "c1", pair, "c1_1", 1, 0.3, 0.7]]
        pd.DataFrame(row, columns=cols).to_parquet(d / "predictions.parquet", index=False)
    assert extract_decoding_runs(cfg, tmp_path / "r", tmp_path / "o").is_file()
    for tag, want in (("matched", ["p1", "c1"]), ("unmatched", ["c1", "c1"])):
        got = pd.read_parquet(tmp_path / f"o/predictions/g1__adhd__{tag}__EC__descriptors.parquet")
        assert got[["Group", "Group_id"]].iloc[0].tolist() == want
