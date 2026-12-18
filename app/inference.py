from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import torch
from .config import digest, load_json, validate_feature
from .vendor.models import build_model
from .vendor.reviewed_models import build_model as build_reviewed_model


class Inference:
    def __new__(cls, manifest_path=None):
        if manifest_path is None:
            return super().__new__(cls)
        manifest = load_json(manifest_path)
        if manifest.get("backend_type") == "rig_extra_trees_v1":
            from .rig_model import RigExtraTrees
            return RigExtraTrees(manifest_path)
        return super().__new__(cls)

    def __init__(self, manifest_path):
        path = Path(manifest_path).resolve()
        m = load_json(path)
        if m.get("schema_version") != 1 or m.get("labels_confirmed") is not True:
            raise ValueError("Manifest requires schema v1 and confirmed class order")
        labels = m["label_order"]
        if not labels or len(set(labels)) != len(labels) or not all(isinstance(x, str) and x for x in labels):
            raise ValueError("Invalid label order")
        if len(labels) != 4 or set(labels) not in ({"N", "B", "IR", "OR"}, {"Normal", "B", "IR", "OR"}):
            raise ValueError("Require four confirmed classes N (or Normal), B, IR, OR in checkpoint order")
        if not m.get("source_revision") or not m.get("provenance") or "REPLACE" in str(m):
            raise ValueError("Complete checkpoint provenance before loading")
        if m.get("domain_validation") != "unvalidated":
            raise ValueError("This release reports all rig inference as Unvalidated")
        self.features = validate_feature(load_json(path.parent / m["feature_config"]))
        input_type = "_".join(self.features["channel_order"])
        if m.get("input_type") != input_type:
            raise ValueError("Manifest input_type must match feature channel_order")
        if input_type == "gasf_cwt" and (m["architecture"] not in ("ResNet18-SE", "ResNet18") or self.features["image_size"] != 224):
            raise ValueError("Proposed input requires ResNet18-SE and 2x224x224 GASF+CWT")
        self.input_shape = (len(self.features["channel_order"]), self.features["image_size"], self.features["image_size"])
        if input_type == "raw1d":
            if m["architecture"] != "WDCNN":
                raise ValueError("Raw1D requires the reviewed WDCNN implementation")
            self.input_shape = (1, self.features["window"])
        if input_type == "gadf" and m["architecture"] not in ("Zhou-CNN-ViT", "Fca-ResNet34"):
            raise ValueError("Unsupported GADF architecture")
        weights = path.parent / m["checkpoint"]
        if not weights.is_file() and m.get("bundle_relative_path"):
            runtime=Path(sys.executable).parent
            candidates=[runtime/"weights"/m["bundle_relative_path"],runtime.parent.parent.parent/"checkpoints"/m["bundle_relative_path"]]
            weights=next((p for p in candidates if p.is_file()),candidates[0])
        if not weights.is_file():
            raise ValueError("Checkpoint missing. Place the verified weights at "+str(weights))
        if digest(weights).lower() != m["sha256"].lower():
            raise ValueError("Checkpoint SHA256 mismatch")
        if m.get("transfer_manifest"):
            if m.get("transfer_manifest_sha256") and digest(path.parent/m["transfer_manifest"])!=m["transfer_manifest_sha256"]:
                raise ValueError("Transfer manifest SHA256 mismatch")
            transfer = load_json(path.parent/m["transfer_manifest"])
            entries = [f for b in transfer["bundles"] for f in b["files"] if f["local_path"].replace("\\", "/") == m["bundle_relative_path"].removeprefix("selected_20261217/")]
            if len(entries) != 1 or entries[0]["sha256"] != m["sha256"] or entries[0]["local_sha256"] != m["sha256"]:
                raise ValueError("Checkpoint does not match verified transfer manifest")
            if digest(path.parent/m["run_config"]) != m["run_config_sha256"]:
                raise ValueError("Run configuration SHA256 mismatch")
            original_config=m["bundle_relative_path"].removeprefix("selected_20261217/").removesuffix(".pth")+"_config.yaml"
            config_entries=[f for b in transfer["bundles"] for f in b["files"] if f["local_path"].replace("\\","/")==original_config]
            if len(config_entries)!=1 or config_entries[0]["sha256"]!=m["run_config_sha256"] or config_entries[0]["local_sha256"]!=m["run_config_sha256"]:
                raise ValueError("Companion run config differs from verified transfer")
            import yaml
            run=yaml.safe_load((path.parent/m["run_config"]).read_text(encoding="utf-8"))
            data=run["data"];cwt=data["cwt"]
            expected=(data["window_size"],data["window_size"]-data["overlap"],data["image_size"],cwt["sampling_rate"])
            actual=tuple(self.features[k] for k in ("window","stride","image_size","training_fs_hz"))
            if expected!=actual or self.features["cwt"]!=dict(cwt["variants"][cwt["wavelet"]],wavelet=cwt["wavelet"]) or data["input_type"]!=input_type or run["model"]["name"]!=m["architecture"] or sorted(run["labels"],key=run["labels"].get)!=labels:
                raise ValueError("Manifest/features/label mapping differ from companion run configuration")
        self.manifest, self.labels = m, labels
        self.snapshot = {"manifest": m, "manifest_sha256": digest(path), "feature_config": self.features}
        self.fallback = None
        self.device = "cpu"
        if m.get("backend", "cpu") not in ("cpu", "cuda", "auto"):
            raise ValueError("Backend must be cpu, cuda or auto")
        if m.get("backend") in ("auto", "cuda"):
            if torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.fallback = "CUDA unavailable; using CPU"
        cfg = {"model": {"name": m["architecture"], "pretrained": False, "dropout": m["dropout"]},
               "labels": {s: i for i, s in enumerate(labels)}, "data": {"input_type": input_type, "window_size": self.features["window"]}}
        self.model = (build_reviewed_model if m.get("reviewed_implementation_revision") else build_model)(cfg)
        # No arbitrary pickle execution, no flexible key stripping or partial loads.
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict) or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
            raise ValueError("Expected a tensor-only state_dict")
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        try:
            self.model.to(self.device)
            self.predict(np.zeros(self.input_shape, np.float32))
        except (RuntimeError, torch.cuda.OutOfMemoryError):
            if self.device == "cpu":
                raise
            self.device = "cpu"
            self.fallback = "GPU initialization failed; using CPU"
            self.model.to("cpu")
            self.predict(np.zeros(self.input_shape, np.float32))

    @torch.inference_mode()
    def predict(self, tensor):
        expected = self.input_shape
        if tensor.shape != expected or not np.isfinite(tensor).all():
            raise ValueError("Invalid model input tensor")
        try:
            y = self.model(torch.from_numpy(tensor)[None].to(self.device))
        except RuntimeError:
            if self.device == "cpu":
                raise
            self.device = "cpu"
            self.fallback = "GPU inference failed; using CPU"
            self.model.to("cpu")
            y = self.model(torch.from_numpy(tensor)[None])
        if y.shape != (1, len(self.labels)) or not torch.isfinite(y).all():
            raise ValueError("Invalid model output shape or values")
        p = y.softmax(1)[0].cpu().numpy()
        return {"class": self.labels[int(p.argmax())], "logits": y[0].cpu().tolist(),
                "probabilities": dict(zip(self.labels, p.tolist())),
                "validation": "Experimental / Unvalidated", "backend": self.device, "fallback": self.fallback}
