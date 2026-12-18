"""Smoke the submitted EXE; all inputs/results are outside the submission folder."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import uuid
from app import __version__
from app.config import digest, resource_root
from scripts.release_paths import distribution_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-root", required=True, type=Path)
    p.add_argument("--recording", required=True, type=Path)
    args = p.parse_args()
    root = resource_root()
    work = args.work_root.resolve()/uuid.uuid4().hex[:8]
    if work.is_relative_to(root):
        raise ValueError("Smoke data must be outside the submission source folder")
    work.mkdir(parents=True)
    exe = distribution_dir()/"BearingDiagnostics.exe"
    env = {k.upper(): v for k,v in os.environ.items()}
    for key in ("PYTHONHOME","PYTHONPATH","VIRTUAL_ENV","CONDA_PREFIX","QT_PLUGIN_PATH","QT_QPA_PLATFORM_PLUGIN_PATH"):
        env.pop(key,None)
    windows = env.get("SYSTEMROOT", "C:/Windows")
    env["PATH"] = str(Path(windows)/"System32")+";"+windows
    commands = [(["--screenshot", str(work/"ready.png"), "--data-root", str(work/"ready")],0),
                (["--analyze", str(args.recording.resolve()), "--data-root", str(work/"offline")],0),
                (["--analyze", str(args.recording.resolve()), "--manifest", str(root/"configs/model/checkpoint_manifest.example.json"), "--data-root", str(work/"reject")],1)]
    settings = work/"settings-smoke-isolated"
    commands.extend((["--settings-smoke", stage, "--data-root", str(settings)],0) for stage in ("apply","restore"))
    runs = []
    for command, expected in commands:
        result = subprocess.run([str(exe), *command], cwd=exe.parent, env=env, timeout=90)
        assert result.returncode == expected, (command, result.returncode)
        runs.append({"arguments":command,"returncode":result.returncode,"expected":expected})
    meta = json.loads(next((work/"offline/recordings").glob("*/session.json")).read_text())
    assert meta["raw_sha256"] == digest(args.recording)
    assert meta["summary"]["counts"].get("features_only",0)>0
    assert meta["model"] is None and not meta["experimental_enabled"]
    assert meta["feature_config"]["channel_order"] == ["gasf","cwt"]
    assert "confirmed class order" in (work/"reject/logs/startup-error.log").read_text()
    assert all(json.loads((settings/f"{stage}.json").read_text())["passed"] for stage in ("apply","restore"))
    report = {"version":__version__,"exe_sha256":digest(exe),"runs":runs,
              "counts":meta["summary"]["counts"],"raw_sha256":meta["raw_sha256"],
              "feature_channel_order":meta["feature_config"]["channel_order"],
              "scope":"Developer Windows; Python/Conda removed from PATH. Offscreen packaged Qt, offline external recording, strict incomplete-manifest rejection, Settings restart. No serial port/checkpoint loaded.",
              "work_root":str(work)}
    (work/"smoke.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
