"""Package this clean source/runtime tree; archive stays outside the tree."""
import argparse
import json
from pathlib import Path
import zipfile
from app.config import digest, resource_root


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    root = resource_root().resolve()
    output = args.output.resolve()
    if output.is_relative_to(root):
        raise ValueError("Archive must be outside submission source to avoid recursive contents")
    forbidden = {".venv", "venv", "__pycache__", ".pytest_cache", "logs", "recordings", "checkpoints", "build", ".git"}
    files = sorted(p for p in root.rglob("*") if p.is_file())
    invalid = []
    for file in files:
        rel = file.relative_to(root)
        if any(part in forbidden for part in rel.parts) or file.suffix.lower() in (".pth", ".pt", ".stream", ".pyc"):
            invalid.append(str(rel))
        if file.suffix.lower() == ".zip" and file.name != "base_library.zip":
            invalid.append(str(rel))
    if invalid:
        raise ValueError(f"Unexpected submission artifacts: {invalid}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for file in files:
            z.write(file, Path("Demonstration")/file.relative_to(root))
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        assert len(z.infolist()) == len(files)
        for name in ("README.md", "app/inference.py", "docs/SUBMISSION_VALIDATION.md", "configs/model/checkpoint_manifest.example.json"):
            assert z.read("Demonstration/"+name) == (root/name).read_bytes()
    print(json.dumps({"archive":str(output),"sha256":digest(output),"bytes":output.stat().st_size,
                      "files":len(files),"zip_crc_ok":True,"excluded_artifacts_check":"passed"},indent=2))


if __name__ == "__main__":
    main()
