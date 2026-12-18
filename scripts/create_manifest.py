"""Prepare an explicit manifest from a supplied run config; no architecture/labels guessing."""
import argparse
import json
import os
from pathlib import Path
import yaml
from app.config import digest, validate_feature


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--run-config", required=True, type=Path)
    p.add_argument("--source-revision", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--confirm-label-order", action="store_true", help="Only after checking the historical run's class-index mapping")
    args = p.parse_args()
    cfg = yaml.safe_load(args.run_config.read_text(encoding="utf-8"))
    labels = cfg["labels"]
    if sorted(labels.values()) != list(range(len(labels))):
        raise ValueError("Run config requires explicit contiguous class indexes")
    data = cfg["data"]
    if data["input_type"] not in ("gasf_cwt", "gasf_gadf_cwt"):
        raise ValueError("Supported inputs: proposed gasf_cwt or explicit legacy gasf_gadf_cwt")
    if data["input_type"] == "gasf_cwt" and (cfg["model"]["name"] != "ResNet18-SE" or data["image_size"] != 224):
        raise ValueError("Proposed run requires ResNet18-SE and 224px GASF+CWT")
    c = data["cwt"]
    feature = {"schema_version": 1, "provenance": f"Run {args.run_id}; config SHA256 {digest(args.run_config)}; revision {args.source_revision}",
               "window": data["window_size"], "stride": data["window_size"]-data["overlap"],
               "image_size": data["image_size"], "channel_order": data["input_type"].split("_"),
               "normalization": "per_window_minmax_-1_1", "paa": "floor_linspace_nonoverlap", "resize": "bilinear_align_corners_false",
               "training_fs_hz": c["sampling_rate"], "cwt": dict(c["variants"][c["wavelet"]], wavelet=c["wavelet"])}
    validate_feature(feature)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    feature_path = args.output.with_name(args.output.stem+".features.json")
    manifest = {"schema_version": 1, "checkpoint": os.path.relpath(args.weights.resolve(), args.output.parent.resolve()),
                "sha256": digest(args.weights), "architecture": cfg["model"]["name"], "input_type": data["input_type"],
                "label_order": sorted(labels, key=labels.get), "labels_confirmed": args.confirm_label_order,
                "source_revision": args.source_revision, "provenance": feature["provenance"],
                "domain_validation": "unvalidated", "feature_config": feature_path.name,
                "backend": "cpu", "dropout": cfg["model"]["dropout"]}
    if args.output.exists() or feature_path.exists():
        raise FileExistsError("Choose a new output manifest path to avoid overwriting provenance")
    feature_path.write_text(json.dumps(feature, indent=2))
    args.output.write_text(json.dumps(manifest, indent=2))
    print(f"Created {args.output}. Confirmed labels: {args.confirm_label_order}. Original-run preprocessing still requires numerical verification.")


if __name__ == "__main__":
    main()
