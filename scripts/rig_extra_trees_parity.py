"""Verify 18 features against all frozen S01-S05 QC windows, no retraining."""
from pathlib import Path
import json
import numpy as np

from app.rig_features import FEATURE_NAMES, xyz_features
from app.config import digest

ROOT = Path(__file__).resolve().parents[1]
QC = ROOT / "outputs/rig_dataset/training_dataset/tile_z_v1"
FOLDERS = {"Normal": "Normal_N01_QC_v1", "IR": "IR01_QC_v1", "OR": "OR01_QC_v1"}


def main():
    protocol = json.loads((ROOT / "outputs/rig_dataset/EXTRA_TREES_TRIAL_v1/protocol.json").read_text())
    assert protocol["feature_names"] == list(FEATURE_NAMES)
    groups = [("S01-S04", ROOT / "outputs/rig_dataset/EXTRA_TREES_TRIAL_v1"),
              ("S05", ROOT / "outputs/rig_dataset/EXTRA_TREES_S05_TEST_v1")]
    report = {"feature_names": list(FEATURE_NAMES), "groups": {}, "runs": {}, "max_abs_error": 0.0,
              "max_relative_error": 0.0, "mismatches": 0}
    for name, folder in groups:
        rows = json.loads((folder / "rows.json").read_text())
        with np.load(folder / "features.npz", allow_pickle=False) as data:
            expected = data["X"]
        assert len(rows) == len(expected)
        cache = {}
        for index, (row, reference) in enumerate(zip(rows, expected)):
            key = (row["label"], row["installation"], row["run"], row["segment"])
            if key not in cache:
                path = QC / FOLDERS[key[0]] / key[1] / key[2] / f"segment_{key[3]:03d}.npz"
                qc = json.loads((path.parent / "qc_report.json").read_text())
                assert digest(path) == qc["segments"][key[3]-1]["sha256"]
                with np.load(path, allow_pickle=False) as data:
                    cache[key] = (data["source_row0"], data["corrected_xyz_g"], data["nominal_xyz_g"])
            positions, corrected, nominal = cache[key]
            offset = int(np.searchsorted(positions, row["source_start_row0"]))
            if positions[offset] != row["source_start_row0"]:
                raise ValueError("Source bound mismatch at " + str(key))
            actual = xyz_features(corrected[offset:offset+1024], nominal[offset:offset+1024])
            error = np.abs(actual-reference)
            report["max_abs_error"] = max(report["max_abs_error"], float(error.max()))
            report["max_relative_error"] = max(report["max_relative_error"], float(np.max(error / np.maximum(np.abs(reference), 1e-12))))
            if not np.allclose(actual, reference, rtol=1e-10, atol=1e-12):
                report["mismatches"] += 1
            run = "/".join(key[:3])
            report["runs"][run] = report["runs"].get(run, 0) + 1
        report["groups"][name] = {"windows": len(rows), "runs": len({"/".join((r["label"],r["installation"],r["run"])) for r in rows})}
    if report["mismatches"] or len(report["runs"]) != 30:
        raise ValueError("Frozen feature parity failed: " + str(report["mismatches"]))
    target = ROOT / "docs/rig_extra_trees_feature_parity.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
