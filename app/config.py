from __future__ import annotations
import hashlib
import json
import os
import math
from pathlib import Path
import sys


def resource_root() -> Path:
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))


def default_data_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "BearingDiagnostics"
    return resource_root()


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def validate_feature(c):
    for key in ("window", "stride", "image_size"):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(f"Invalid {key}")
    if not 1 <= c["stride"] <= c["window"] or c["image_size"] > c["window"]:
        raise ValueError("Require stride <= window and image size <= window")
    if c["window"] > 65536 or c["image_size"] > 1024 or c["paa"] != "floor_linspace_nonoverlap":
        raise ValueError("Unsupported PAA or feature size beyond runtime limits")
    if c["normalization"] != "per_window_minmax_-1_1" or c["resize"] != "bilinear_align_corners_false":
        raise ValueError("Unsupported normalization or resize")
    if c["channel_order"] not in (["gasf", "cwt"], ["gasf", "gadf", "cwt"], ["gadf"], ["raw1d"]):
        raise ValueError("Unsupported model channel order")
    w = c["cwt"]
    if w["scale_spacing"] not in ("geometric", "linear") or w["method"] not in ("fft", "conv"):
        raise ValueError("Unsupported CWT spacing or method")
    if w["normalization"] not in ("minmax", "max") or not 0 < w["min_scale"] <= w["max_scale"]:
        raise ValueError("Invalid CWT normalization or scales")
    if type(w["scales"]) is not int or not 1 <= w["scales"] <= 1024 or not math.isfinite(c["training_fs_hz"]) or c["training_fs_hz"] <= 0:
        raise ValueError("Invalid CWT scale count or training rate")
    if not all(math.isfinite(w[k]) for k in ("min_scale", "max_scale")):
        raise ValueError("Non-finite CWT scale")
    return c


def validate_device(c):
    if c["protocol"] not in ("legacy_csv_v1", "bd_binary_v2"):
        raise ValueError("Unsupported protocol; BEGIN/END blocks require a separate adapter")
    if c["timestamp_unit"] != "us" or c["axis"] not in ("x", "y", "z"):
        raise ValueError("Require microsecond timestamps and x/y/z axis")
    if sorted(c["columns"].values()) != [0, 1, 2, 3]:
        raise ValueError("Column mapping must be a permutation of 0..3")
    if c["timestamp_bits"] != (32 if c["protocol"] == "legacy_csv_v1" else 64):
        raise ValueError("Unsupported clock width for protocol")
    if c["baud"] < 1 or not math.isfinite(c["raw_to_g"]) or c["raw_to_g"] <= 0 or c["gap_us"] < 1 or c["timeout_s"] <= 0:
        raise ValueError("Invalid baud, scale or gap")
    return c
