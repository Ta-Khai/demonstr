"""Audit three saved S05 R01 rig replays against frozen XYZ vectors/predictions."""
from collections import Counter
from pathlib import Path
import csv
import json
import numpy as np

from app.config import digest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/rig_dataset/EXTRA_TREES_S05_TEST_v1"
REPLAY = ROOT / "build/rig_extra_trees_replay"


def main():
    frozen_rows = json.loads((SOURCE / "rows.json").read_text())
    with np.load(SOURCE / "features.npz", allow_pickle=False) as data:
        frozen_x = data["X"]
    with (SOURCE / "test_predictions.csv").open(newline="", encoding="utf-8") as stream:
        frozen_predictions = list(csv.DictReader(stream))
    report = {"scope": "S05 R01 per class; frozen S05 is already-open regression reference, not new independent test",
              "classes": {}, "feature_max_abs_error": 0.0, "probability_max_abs_error": 0.0,
              "label_mismatches": 0}
    for label in ("Normal", "IR", "OR"):
        target = REPLAY / ("app_"+label) / "recordings"
        folder = sorted(target.iterdir())[-1]
        session = json.loads((folder / "session.json").read_text())
        assert session["summary"]["completion_state"] == "Completed" and not session["summary"]["error"]
        assert session["raw_sha256"] == digest(folder / "raw.stream")
        source_raw = REPLAY / "S05" / label / "raw.stream"
        assert session["raw_sha256"] == digest(source_raw)
        if session["summary"]["counts"]["sample"] < 180000:
            raise ValueError("Replay shorter than approximately 60 nominal seconds")
        lookup = {int(r["source_start_row0"]): (frozen_x[i], frozen_predictions[i])
                  for i, r in enumerate(frozen_rows) if r["label"] == label and r["run"] == "R01"}
        rows = [json.loads(s) for s in (folder / "windows.jsonl").read_text().splitlines()]
        counts = Counter(r["status"] for r in rows)
        for row in rows:
            if row["status"] != "predicted":
                continue
            if row["source_start_row0"] not in lookup:
                raise ValueError("App predicted a window outside the frozen QC set")
            features, prediction = lookup[row["source_start_row0"]]
            feature_error = float(np.max(np.abs(np.asarray(row["features"])-features)))
            probabilities = row["prediction"]["probabilities"]
            probability_error = max(abs(probabilities[name]-float(prediction[name])) for name in ("IR","Normal","OR"))
            report["feature_max_abs_error"] = max(report["feature_max_abs_error"], feature_error)
            report["probability_max_abs_error"] = max(report["probability_max_abs_error"], probability_error)
            report["label_mismatches"] += row["prediction"]["class"] != prediction["prediction"]
        if report["feature_max_abs_error"] > 1e-12 or report["probability_max_abs_error"] > 1e-6 or report["label_mismatches"]:
            raise ValueError("Replay differs from frozen reference")
        report["classes"][label] = {"session": str(folder.relative_to(ROOT)), "raw_sha256": session["raw_sha256"],
                                    "source_samples": session["summary"]["counts"]["sample"],
                                    "frozen_qc_windows": len(lookup), "app_results": dict(counts),
                                    "rejected_candidates_outside_frozen_qc": sum(r["status"] != "predicted" and r["source_start_row0"] not in lookup for r in rows),
                                    "prediction_counts": session["summary"]["prediction_counts"],
                                    "xy_warning_predicted": sum(r["status"] == "predicted" and r["quality"].get("xy_range_warning", False) for r in rows),
                                    "unconfirmed_at_eof": sum("lookahead" in r.get("reason", "") for r in rows),
                                    "no_worker_error": True}
    destination = ROOT / "docs/rig_extra_trees_replay.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
