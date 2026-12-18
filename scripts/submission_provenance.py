"""Portable source provenance, with no dependency on archived recordings/ZIPs."""
import json
from app import __version__
from app.config import resource_root, digest


def main():
    root = resource_root()
    hashes = {str(p.relative_to(root)): digest(p) for p in sorted((root/"app").rglob("*.py"))}
    report = {"app_version": __version__, "application_sha256": hashes,
              "model_reference": json.loads((root/"inputs/reviewed_reference_20261217/provenance.json").read_text(encoding="utf-8")),
              "scope": "Four transferred DL checkpoints and the frozen Rig Extra Trees model with companion run configs; reviewed implementation snapshot, historical training revision unknown. Calibration provisional. No rig-accuracy or sensor-rate validation. No flash/thesis writes."}
    docs = root/"docs"
    (docs/"PROVENANCE.json").write_text(json.dumps(report, indent=2))
    (docs/"build-info.json").write_text(json.dumps({"app_version":__version__, "application_sha256":hashes}, indent=2))


if __name__ == "__main__":
    main()
