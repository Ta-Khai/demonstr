"""Hash-gated, pickle-free inference for the frozen Rig Extra Trees v1 forest."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

from .config import digest, load_json, validate_feature
from .rig_features import FEATURE_NAMES


class RigExtraTrees:
    backend_type = "rig_extra_trees_v1"

    def __init__(self, manifest_path):
        path = Path(manifest_path).resolve()
        manifest = load_json(path)
        if manifest.get("schema_version") != 2 or manifest.get("backend_type") != self.backend_type:
            raise ValueError("Unsupported Rig Extra Trees manifest")
        if manifest.get("architecture") != "Rig Extra Trees v1" or manifest.get("label_order") != ["IR", "Normal", "OR"]:
            raise ValueError("Unexpected Rig Extra Trees label mapping")
        if manifest.get("feature_names") != list(FEATURE_NAMES) or manifest.get("window") != 1024 or manifest.get("stride") != 512:
            raise ValueError("Rig Extra Trees feature definition differs from frozen protocol")
        if manifest.get("input_type") != "xyz_stats18" or manifest.get("qc_guard_samples") != 1023:
            raise ValueError("Unsupported Rig Extra Trees input or QC policy")
        preview_path = path.parent / manifest["preview_config"]
        if digest(preview_path) != manifest.get("preview_sha256"):
            raise ValueError("Rig preview configuration SHA256 mismatch")
        self.features = validate_feature(load_json(preview_path))
        if (self.features["window"], self.features["stride"], self.features["image_size"], self.features["training_fs_hz"]) != (1024, 512, 224, 3200):
            raise ValueError("Rig preview must use nominal 3200 Hz, 1024/512, 224x224")
        archive = path.parent / manifest["portable_forest"]
        original = path.parent / manifest["original_joblib"]
        if not archive.is_file() or not original.is_file():
            runtime = Path(sys.executable).parent / "weights" / "rig_extra_trees_v1"
            archive = runtime / Path(manifest["portable_forest"]).name
            original = runtime / Path(manifest["original_joblib"]).name
        if not archive.is_file() or digest(archive) != manifest["portable_sha256"]:
            raise ValueError("Rig Extra Trees portable forest missing or SHA256 mismatch")
        if not original.is_file() or digest(original) != manifest["original_sha256"]:
            raise ValueError("Rig Extra Trees original joblib missing or SHA256 mismatch")
        with np.load(archive, allow_pickle=False) as data:
            self.offsets = data["offsets"].astype(np.int64)
            self.left = data["left"].astype(np.int32)
            self.right = data["right"].astype(np.int32)
            self.feature = data["feature"].astype(np.int32)
            self.threshold = data["threshold"].astype(np.float64)
            self.values = data["values"].astype(np.float64)
            classes = data["classes"].tolist()
        if (classes != manifest["label_order"] or len(self.offsets) != 501 or
                self.offsets[0] != 0 or self.offsets[-1] != len(self.left) or
                any(len(v) != len(self.left) for v in (self.right, self.feature, self.threshold, self.values)) or
                self.values.shape[1:] != (3,)):
            raise ValueError("Invalid Rig Extra Trees portable forest structure")
        self.manifest = manifest
        self.labels = classes
        self.snapshot = {"manifest": manifest, "manifest_sha256": digest(path),
                         "feature_config": self.features, "original_joblib_sha256": digest(original),
                         "portable_sha256": digest(archive)}
        self.device = "cpu"
        self.fallback = None

    def predict(self, vector):
        x = np.asarray(vector, dtype=np.float64)
        if x.shape != (18,) or not np.isfinite(x).all():
            raise ValueError("Rig Extra Trees requires one finite 18-feature XYZ vector")
        # sklearn's tree traversal casts the input to float32 before comparing thresholds.
        x = x.astype(np.float32)
        probabilities = np.zeros(3, dtype=np.float64)
        for start, stop in zip(self.offsets[:-1], self.offsets[1:]):
            node = int(start)
            while self.left[node] >= 0:
                node = int(start + (self.left[node] if x[self.feature[node]] <= self.threshold[node] else self.right[node]))
                if node >= stop:
                    raise ValueError("Corrupt Rig Extra Trees node index")
            probabilities += self.values[node]
        probabilities /= 500
        if not np.isfinite(probabilities).all() or not np.isclose(probabilities.sum(), 1, atol=1e-9):
            raise ValueError("Invalid Rig Extra Trees probabilities")
        return {"class": self.labels[int(np.argmax(probabilities))],
                "probabilities": dict(zip(self.labels, probabilities.tolist())),
                "validation": "Experimental / limited rig scope", "backend": "cpu", "fallback": None}
