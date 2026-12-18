import json
import zipfile
import shutil
from app.config import digest, resource_root
from app import __version__
from scripts.release_paths import distribution_dir


def main():
    root = resource_root()
    folder = distribution_dir()
    for name in ("USER_GUIDE.md", "VALIDATION.md", "PROTOCOL.md", "SCHEMAS.md", "ACCEPTANCE_GATES.md", "RESEARCH_VALIDATION.md", "SERIAL_REPEAT_REPORT.md", "SETTINGS_SERIAL_FOLLOWUP_REPORT.md", "SETTINGS_SERIAL_FOLLOWUP_REPORT.json", "HARDWARE_FLASH_20261207.md", "HARDWARE_FLASH_20261207.json", "feature_parity.json", "benchmark.json", "stress-report.json", "package-smoke.json", "package-source-check.json", "firmware-build.json", "test-results.xml"):
        shutil.copy2(root/"docs"/name, folder/"docs"/name)
    shutil.copytree(root/"docs/schemas", folder/"docs/schemas", dirs_exist_ok=True)
    shutil.copytree(root/"docs/ui_revision", folder/"docs/ui_revision", dirs_exist_ok=True)
    shutil.copytree(root/"docs/settings_followup", folder/"docs/settings_followup", dirs_exist_ok=True)
    shutil.copytree(root/"docs/serial_repeat", folder/"docs/serial_repeat", dirs_exist_ok=True)
    shutil.copytree(root/"docs/archive", folder/"docs/archive", dirs_exist_ok=True)
    shutil.copy2(root/"README.md", folder/"README.md")
    archive = root/f"dist/BearingDiagnostics-{__version__}-win-x64.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(folder.parent))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None, "Archive CRC check failed"
        for name in ("README.md", "docs/VALIDATION.md", "docs/USER_GUIDE.md", "docs/SERIAL_REPEAT_REPORT.md", "docs/SETTINGS_SERIAL_FOLLOWUP_REPORT.json", "docs/package-source-check.json"):
            assert z.read("BearingDiagnostics/"+name) == (folder/name).read_bytes(), name
    info = {"archive": archive.name, "sha256": digest(archive), "bytes": archive.stat().st_size,
            "exe_sha256": digest(folder/"BearingDiagnostics.exe"), "zip_crc_verified": True,
            "current_documents_match": True}
    (root/"dist/release.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
