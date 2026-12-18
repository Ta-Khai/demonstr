"""Run the frozen EXE on copied existing raw; no COM port or flashing."""
import json
import os
from pathlib import Path
import subprocess
import uuid
from app.config import digest, resource_root
from scripts.release_paths import distribution_dir
from scripts.serial_evidence import read_recording


def main():
    root = resource_root()
    exe = distribution_dir()/"BearingDiagnostics.exe"
    base = root/"build/serial-repeat-package"/uuid.uuid4().hex[:8]
    base.mkdir(parents=True)
    env = {k.upper(): v for k, v in os.environ.items()}
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
        env.pop(key, None)
    windows = env.get("SYSTEMROOT", "C:/Windows")
    env["PATH"] = str(Path(windows)/"System32")+";"+windows
    results = []
    for name in ("20261207T090636Z_4f6c562c", "20261207T091512Z_841cc882"):
        before, members, data, meta = read_recording(root/f"{name}.zip")
        folder = base/name
        folder.mkdir()
        raw = folder/"raw.stream"
        raw.write_bytes(data["raw.stream"])
        (folder/"device.json").write_text(json.dumps(meta["device"]))
        (folder/"features.json").write_text(json.dumps(meta["feature_config"]))
        command = [str(exe), "--analyze", str(raw), "--device", str(folder/"device.json"),
                   "--features", str(folder/"features.json"), "--data-root", str(folder/"output")]
        result = subprocess.run(command, cwd=exe.parent, env=env, timeout=90)
        assert result.returncode == 0
        session = next((folder/"output/recordings").glob("*/session.json"))
        replay = json.loads(session.read_text())
        counts = replay["summary"]["counts"]
        for key in ("sample", "invalid", "device_error_flags", "features_only", "sequence_gap", "startup_framing_recovery"):
            assert counts[key] == meta["summary"]["counts"][key], (name, key, counts)
        assert not counts.get("skipped", 0) and not counts.get("failed", 0)
        assert replay["summary"]["completion_state"] == "Completed"
        assert counts.get("stop_truncated_tail", 0) == 0  # A file EOF is not a user Stop.
        assert replay["raw_sha256"] == meta["raw_sha256"] == digest(raw)
        assert replay["model"] is None and not replay["experimental_enabled"]
        assert digest(root/f"{name}.zip") == before
        results.append({"input_zip": name+".zip", "passed": True, "raw_sha256": replay["raw_sha256"],
                        "counts": counts, "qc_context": replay["summary"]["qc_context"],
                        "session": str(session.relative_to(root)), "model": None, "experimental_enabled": False})
    report = {"scope": "Developer Windows; frozen EXE, Python removed from PATH, workspace copies, offline EOF; no serial opened",
              "exe_sha256": digest(exe), "sessions": results}
    (root/"docs/serial_repeat/package-real-raw.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
