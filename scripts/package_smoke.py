"""Smoke-test the bundled EXE with Python paths removed; not a clean-machine claim."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import uuid
from app.config import digest, resource_root
from scripts.release_paths import distribution_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exe", type=Path)
    args = p.parse_args()
    root = resource_root()
    exe = (args.exe or distribution_dir()/"BearingDiagnostics.exe").resolve()
    data = root/"build/package-smoke"
    data.mkdir(parents=True, exist_ok=True)
    env = {k.upper(): v for k, v in os.environ.items()}
    for name in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
        env.pop(name, None)
    windows = env.get("SYSTEMROOT", "C:/Windows")
    env["PATH"] = str(Path(windows)/"System32")+";"+windows
    commands = [[str(exe), "--analyze", str(root/"esp32_capture_921600.txt"), "--data-root", str(data/"valid")],
                [str(exe), "--analyze", str(root/"esp32_capture.txt"), "--data-root", str(data/"invalid")],
                [str(exe), "--screenshot", str(root/"docs/ui_packaged.png"), "--data-root", str(data/"ui")],
                [str(exe), "--analyze", str(root/"esp32_capture_921600.txt"), "--manifest", str(root/"configs/model/checkpoint_manifest.example.json"), "--data-root", str(data/"manifest")]]
    runs = []
    for command, expected in zip(commands, (0, 1, 0, 1)):
        began = time.perf_counter()
        result = subprocess.run(command, cwd=exe.parent, env=env, timeout=120)
        runs.append({"command": command, "returncode": result.returncode, "expected": expected, "elapsed_s": time.perf_counter()-began})
        if result.returncode != expected:
            raise RuntimeError(f"Packaged smoke failed: {runs[-1]}")
    meta_path = sorted((data/"valid/recordings").glob("*/session.json"))[-1]
    meta = json.loads(meta_path.read_text())
    assert meta["summary"]["counts"]["features_only"] == 18
    assert meta["raw_sha256"] == digest(root/"esp32_capture_921600.txt")
    bad_path = sorted((data/"invalid/recordings").glob("*/session.json"))[-1]
    bad = json.loads(bad_path.read_text())
    assert "No valid samples" in bad["summary"]["error"]
    rejection = (data/"manifest/logs/startup-error.log").read_text(encoding="utf-8")
    assert "confirmed class order" in rejection, rejection
    settings_data = data/uuid.uuid4().hex[:8]/"settings-smoke-isolated"
    settings_checks = []
    from app import __version__
    evidence = root/("docs/serial_repeat/package_settings" if __version__ == "0.2.2" else "docs/settings_followup/package_settings")
    evidence.mkdir(parents=True, exist_ok=True)
    import shutil
    for stage in ("apply", "restore"):
        result = subprocess.run([str(exe), "--settings-smoke", stage, "--data-root", str(settings_data)], cwd=exe.parent, env=env, timeout=60)
        assert result.returncode == 0, f"Packaged Settings {stage} failed"
        check = json.loads((settings_data/f"{stage}.json").read_text())
        assert check["passed"] and check["model"] is None and not check["experimental_enabled"]
        settings_checks.append(check)
    for capture in settings_data.glob("*.png"):
        shutil.copy2(capture, evidence/capture.name)
    report = {"scope": "Development Windows only, PATH excludes Python/venv/Conda; NOT an independent clean Windows machine; no checkpoint or serial opened",
              "exe_sha256": digest(exe), "runs": runs, "valid_session": str(meta_path.relative_to(root)),
              "invalid_session": str(bad_path.relative_to(root)), "valid_counts": meta["summary"]["counts"],
              "raw_sha256": meta["raw_sha256"], "build_info_present": "application" in meta,
              "model_module_import_and_unconfirmed_manifest_rejection": "passed; no actual checkpoint loaded",
              "packaged_settings_checks": settings_checks,
              "package_bytes": sum(x.stat().st_size for x in exe.parent.rglob("*") if x.is_file())}
    (root/"docs/package-smoke.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
