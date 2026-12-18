"""Allowlisted clean copy. Never removes anything from the development source."""
from pathlib import Path
import json
import shutil


def main():
    root = Path(__file__).resolve().parents[1]
    dest = root/"Demonstration"
    if dest.exists():
        raise FileExistsError("Demonstration already exists; inspect it before replacing files")
    names = ["README.md", "run_app.py", "requirements-lock.txt", "app", "configs", "docs/proposed_reference",
             "docs/USER_GUIDE.md", "docs/MODEL_ALIGNMENT.md", "docs/SCHEMAS.md", "docs/PROTOCOL.md", "docs/schemas",
             "tests/conftest.py", "tests/test_proposed_model.py"]
    names += ["scripts/"+n for n in ("build_submission.ps1", "submission_provenance.py", "submission_smoke.py",
                                    "bundle_native.py", "bundle_licenses.py", "release_paths.py", "verify_package_source.py",
                                    "create_manifest.py", "evaluate_sessions.py", "setup_submission.ps1", "run_submission.ps1", "trim_submission_runtime.py", "package_submission.py")]
    for name in names:
        source, target = root/name, dest/name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
        else:
            shutil.copy2(source, target)
    (dest/"SUBMISSION_CONTENTS.json").write_text(json.dumps({"included_sources":names,
        "excluded":"Checkpoints/weights, raw recordings, session ZIPs, logs, venv, Python/test caches, historical docs/artifacts, old builds/EXEs, firmware/toolchains, ML datasets/training outputs. Runtime dependencies in dist are required.",
        "source_untouched":"Only filtered copying; original workspace data retained."}, indent=2))
    print(dest)


if __name__ == "__main__":
    main()
