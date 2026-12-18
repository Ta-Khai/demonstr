"""One-time conversion of a pinned, trusted joblib; never fits a model."""
from pathlib import Path
import csv
import json
import warnings

import joblib
import numpy as np
from sklearn.exceptions import InconsistentVersionWarning

from app.config import digest
from app.rig_features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/rig_dataset/EXTRA_TREES_TRIAL_v1/ExtraTrees_rig_xyz_v1.joblib"
DEST = ROOT / "checkpoints/rig_extra_trees_v1/ExtraTrees_rig_xyz_v1_portable.npz"
ORIGINAL_HASH = "9de903f137ee61440b43a61f2997e7182c06043ecc3ed382ec2e0105851cd450"


def main():
    if digest(SOURCE) != ORIGINAL_HASH:
        raise ValueError("Frozen source model SHA256 mismatch")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        bundle = joblib.load(SOURCE)
    model, protocol = bundle["model"], bundle["protocol"]
    if protocol["feature_names"] != list(FEATURE_NAMES) or model.classes_.tolist() != ["IR", "Normal", "OR"] or len(model.estimators_) != 500:
        raise ValueError("Frozen model/protocol structure mismatch")
    offsets = [0]
    left, right, feature, threshold, values = [], [], [], [], []
    for estimator in model.estimators_:
        tree = estimator.tree_
        left.append(tree.children_left.astype(np.int32))
        right.append(tree.children_right.astype(np.int32))
        feature.append(tree.feature.astype(np.int32))
        threshold.append(tree.threshold.astype(np.float64))
        values.append(tree.value[:, 0, :].astype(np.float64))
        offsets.append(offsets[-1] + tree.node_count)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DEST, offsets=np.asarray(offsets, np.int64),
                        left=np.concatenate(left), right=np.concatenate(right),
                        feature=np.concatenate(feature), threshold=np.concatenate(threshold),
                        values=np.concatenate(values), classes=np.asarray(model.classes_))
    original = DEST.parent / SOURCE.name
    if not original.exists():
        original.write_bytes(SOURCE.read_bytes())
    if digest(original) != ORIGINAL_HASH:
        raise ValueError("App bundle original model differs from frozen source")
    report = {"original_sha256": ORIGINAL_HASH, "portable_sha256": digest(DEST),
              "source_sklearn": "1.4.2", "conversion_sklearn": __import__("sklearn").__version__,
              "tree_count": 500, "node_count": offsets[-1], "parity": {}}
    # The converted forest must match both frozen validation and already-open S05
    # predictions. No fitting, model selection, or threshold adjustment occurs here.
    from app.rig_model import RigExtraTrees
    manifest = ROOT / "configs/model/rig_extra_trees_v1/manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    preview = json.loads((ROOT / "configs/model/selected/EXP0054.features.json").read_text(encoding="utf-8"))
    preview["training_fs_hz"] = 3200
    preview["provenance"] = "Rig Extra Trees v1 Z preview only; 3200 Hz declared ODR, physical rate unverified; not model input"
    (manifest.parent / "preview.json").write_text(json.dumps(preview, indent=2), encoding="utf-8")
    manifest_data = {
        "schema_version": 2, "backend_type": "rig_extra_trees_v1", "architecture": "Rig Extra Trees v1",
        "input_type": "xyz_stats18", "label_order": ["IR", "Normal", "OR"],
        "feature_names": list(FEATURE_NAMES), "window": 1024, "stride": 512,
        "qc_guard_samples": 1023, "preview_config": "preview.json",
        "preview_sha256": digest(manifest.parent / "preview.json"),
        "original_joblib": "../../../checkpoints/rig_extra_trees_v1/ExtraTrees_rig_xyz_v1.joblib",
        "original_sha256": ORIGINAL_HASH,
        "portable_forest": "../../../checkpoints/rig_extra_trees_v1/ExtraTrees_rig_xyz_v1_portable.npz",
        "portable_sha256": digest(DEST),
        "calibration_policy": "provisional six-pose nominal XYZ offset/gain once; passing same-mount baseline with |uZ| >= 0.9",
        "signal_units": "g", "signal_preview": "sign(uZ)*(correctedZ-baseline.meanZ)",
        "qc_policy": "X/Y near-range warning retained; Z near-range, invalid raw and transport/status risks excluded with +/-1023 samples; confirmed after future samples and status",
        "provenance": "Frozen S01-S03 train, S04 validation, S05 already-open test; original SHA256 pinned; converted without refit",
        "source_sklearn": "1.4.2", "runtime": "portable NumPy forest, CPU", "domain_validation": "limited fixed-low-speed tile rig; one bearing per class; motor OFF untested",
    }
    manifest.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
    portable = RigExtraTrees(manifest)
    for group, feature_file, csv_file, mask_name in (
        ("S04", ROOT / "outputs/rig_dataset/EXTRA_TREES_TRIAL_v1/features.npz",
         ROOT / "outputs/rig_dataset/EXTRA_TREES_TRIAL_v1/validation_predictions.csv", "validation"),
        ("S05", ROOT / "outputs/rig_dataset/EXTRA_TREES_S05_TEST_v1/features.npz",
         ROOT / "outputs/rig_dataset/EXTRA_TREES_S05_TEST_v1/test_predictions.csv", "test"),
    ):
        with np.load(feature_file, allow_pickle=False) as data:
            mask = data["split"] == mask_name
            x = data["X"][mask]
        with csv_file.open(newline="", encoding="utf-8") as stream:
            saved = list(csv.DictReader(stream))
        if len(saved) != len(x):
            raise ValueError(group + " window count mismatch")
        predicted = model.predict(x)
        model_probability = model.predict_proba(x)
        worst = 0.0
        wrong_saved = wrong_original = 0
        for i, vector in enumerate(x):
            p = portable.predict(vector)
            expected = np.asarray([float(saved[i][c]) for c in portable.labels])
            actual = np.asarray(list(p["probabilities"].values()))
            worst = max(worst, float(np.max(np.abs(expected - actual))))
            wrong_saved += p["class"] != saved[i]["prediction"]
            wrong_original += p["class"] != predicted[i]
            worst = max(worst, float(np.max(np.abs(model_probability[i] - actual))))
        if wrong_saved or wrong_original or worst > 1e-6:
            raise ValueError(f"{group} portable parity failed: {wrong_saved}, {wrong_original}, {worst}")
        report["parity"][group] = {"windows": len(x), "label_mismatches_vs_frozen": wrong_saved,
                                   "label_mismatches_vs_original": wrong_original,
                                   "max_probability_abs_error": worst}
    destination = ROOT / "docs/rig_extra_trees_conversion.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
