"""CPU EXE smoke on saved rig raw and Qt offscreen; no serial opened."""
import json
import os
from pathlib import Path
import subprocess

from app.config import digest, load_json, resource_root
from scripts.release_paths import distribution_dir


def main():
    root = resource_root()
    folder = distribution_dir()
    exe = folder / "BearingDiagnostics.exe"
    manifest = folder / "_internal/configs/model/rig_extra_trees_v1/manifest.json"
    device = folder / "_internal/configs/device/bd_binary_v2.json"
    source = root / "build/rig_extra_trees_replay/S05/Normal/raw.stream"
    output = root / "build/rig_extra_trees_package_smoke"
    output.mkdir(parents=True, exist_ok=True)
    env = {k.upper(): v for k, v in os.environ.items()}
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
        env.pop(key, None)
    windows = env.get("SYSTEMROOT", "C:/Windows")
    env["PATH"] = str(Path(windows) / "System32") + ";" + windows
    commands = [
        ["--integration-smoke", output / "ui", "--data-root", output / "ui_data"],
        ["--analyze", source, "--device", device, "--manifest", manifest,
         "--experimental", "--data-root", output / "replay"],
        ["--analyze", root / "build/model-sensor-compare/synthetic_transport.stream", "--device", device,
         "--manifest", folder / "_internal/configs/model/selected/EXP0018.manifest.json",
         "--experimental", "--data-root", output / "dl_compatibility"],
    ]
    for command in commands:
        result = subprocess.run([str(exe), *map(str, command)], cwd=folder, env=env, timeout=180)
        if result.returncode:
            raise RuntimeError(f"Packaged smoke failed with code {result.returncode}: {command}")
    session_path = sorted((output / "replay/recordings").glob("*/session.json"))[-1]
    session = load_json(session_path)
    rows = [json.loads(s) for s in (session_path.parent / "windows.jsonl").read_text().splitlines()]
    first = next(row for row in rows if row["status"] == "predicted")
    if (session["summary"]["counts"]["predicted"] < 300 or session["summary"]["error"] or
            session["raw_sha256"] != digest(source) or len(first["features"]) != 18 or
            set(first["prediction"]["probabilities"]) != {"IR", "Normal", "OR"}):
        raise ValueError("Packaged rig model/replay output invalid")
    ui = load_json(output / "ui/ui.json")
    if ui["catalog_items"] != 6 or ui["experimental_default"]:
        raise ValueError("Packaged UI catalog/opt-in mismatch")
    dl_session = load_json(sorted((output / "dl_compatibility/recordings").glob("*/session.json"))[-1])
    if dl_session["summary"]["counts"].get("predicted") != 1 or dl_session["summary"]["error"]:
        raise ValueError("Previously selected DL checkpoint failed in the package")
    report = {"exe_sha256": digest(exe), "manifest_sha256": digest(manifest),
              "original_model_sha256": digest(folder / "_internal/checkpoints/rig_extra_trees_v1/ExtraTrees_rig_xyz_v1.joblib"),
              "portable_model_sha256": digest(folder / "_internal/checkpoints/rig_extra_trees_v1/ExtraTrees_rig_xyz_v1_portable.npz"),
              "source_raw_sha256": digest(source), "predicted": session["summary"]["counts"]["predicted"],
              "skipped": session["summary"]["counts"].get("skipped", 0),
              "three_classes_only": True, "ui_catalog_items": ui["catalog_items"],
              "experimental_default": ui["experimental_default"], "no_serial_opened": True,
              "no_python_on_path": True, "dl_EXP0018_loaded_and_predicted": True,
              "session": str(session_path.relative_to(root))}
    (root / "docs/rig_extra_trees_package_smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
