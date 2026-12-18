import json
from app.config import digest, resource_root
from app import __version__


def main():
    root = resource_root()
    reference = root/"ml_reference/Bearing_GAF_HybridDL-data-pipeline-benchmark"
    files = [root/"Bearing_Repository.zip", root/"inputs/firmware_candidates/sketch_dec3a.ino", root/"esp32_capture_921600.txt", root/"esp32_capture.txt"]
    files += sorted(p for p in reference.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    files += sorted(p for p in (root/"app/vendor").glob("*.py"))
    app_hashes = {str(p.relative_to(root)): digest(p) for p in sorted((root/"app").rglob("*.py"))}
    report = {"archive_sha256": digest(root/"Bearing_Repository.zip"), "revision": "ZIP snapshot; no git commit metadata; historical training run NOT established",
              "upstream_used": False, "instructions": "README and CONTRIBUTING inspected; training setup (Conda/wandb) is not the offline runtime workflow; original ZIP preserved",
              "vendor_changes": "models.py imports point to package-local modules; inference-only registry replaces DataLoader import; attention_modules.py and zhou_cnn_vit.py copied unchanged. Training source remains unchanged in ml_reference.",
              "application_sha256": app_hashes,
              "hashes": {str(p.relative_to(root)): digest(p) for p in files}}
    (root/"docs/PROVENANCE.json").write_text(json.dumps(report, indent=2))
    (root/"docs/build-info.json").write_text(json.dumps({"app_version": __version__, "application_sha256": app_hashes}, indent=2))


if __name__ == "__main__":
    main()
