"""Atomic, data-only preferences. Never restores a model or inference opt-in."""
from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path
import uuid
from .config import config_hash, digest, load_json, validate_device, validate_feature
import pywt


def validated_feature(config):
    validate_feature(config)
    pywt.ContinuousWavelet(config["cwt"]["wavelet"])
    return config


class Preferences:
    def __init__(self, path):
        self.path = Path(path)

    def save(self, state):
        # Explicit allowlist: no specimen metadata, model path, weights or opt-in.
        value = {k: deepcopy(state[k]) for k in ("device", "feature", "device_source", "feature_source", "data_root", "mode")}
        validate_device(value["device"])
        validated_feature(value["feature"])
        if value["mode"] not in ("Replay", "Offline analysis", "Serial"):
            raise ValueError("Invalid saved mode")
        value["schema_version"] = 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name+"."+uuid.uuid4().hex+".tmp")
        try:
            temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def restore(self):
        if not self.path.exists():
            return None, []
        try:
            state = load_json(self.path)
            if state["schema_version"] != 1:
                raise ValueError("Unsupported preference version")
            validate_device(state["device"])
            validated_feature(state["feature"])
            if state["mode"] not in ("Replay", "Offline analysis", "Serial"):
                raise ValueError("Invalid mode")
            if not isinstance(state["data_root"], str) or not Path(state["data_root"]).is_absolute():
                raise ValueError("Data folder must be absolute")
            warnings = []
            for key, validator in (("device", validate_device), ("feature", validated_feature)):
                source = state[key+"_source"]
                if not isinstance(source, dict) or not isinstance(source.get("name"), str) or not isinstance(source.get("path"), str):
                    raise ValueError("Invalid profile source fields")
                if source.get("kind") not in ("built_in", "file", "custom"):
                    raise ValueError("Invalid profile provenance")
                if source.get("path"):
                    path = Path(source["path"])
                    try:
                        validator(load_json(path))
                        if digest(path) != source["sha256"]:
                            warnings.append(f"{key.title()} profile changed: {path}. Restored the last applied snapshot; Apply to accept the file again.")
                    except (OSError, ValueError, KeyError, TypeError) as e:
                        warnings.append(f"{key.title()} profile unavailable: {path} ({e}). Restored the last applied snapshot.")
            # Unknown extra keys (including old/injected model/opt-in) are ignored.
            return {k: deepcopy(state[k]) for k in ("device", "feature", "device_source", "feature_source", "data_root", "mode")}, warnings
        except (OSError, ValueError, KeyError, TypeError) as e:
            return None, [f"Saved settings could not be restored ({e}). Built-in profiles are active. Review Settings."]


def profile_source(kind, name, path=None):
    return {"kind": kind, "name": name, "path": str(Path(path).resolve()) if path else "",
            "sha256": digest(Path(path)) if path else None}


def source_label(source):
    label = {"built_in": "Built-in", "file": "File", "custom": "Custom", "model": "Model-locked"}.get(source["kind"], source["kind"])
    return f"{label}: {source['name']}" + (f"\n{source['path']}" if source.get("path") else "")
