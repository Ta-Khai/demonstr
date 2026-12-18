"""Runtime-only release; original selected weights remain one external directory."""
import json
from pathlib import Path
import shutil
import zipfile
from app import __version__
from app.config import resource_root,digest
from scripts.release_paths import distribution_dir


def main():
    root=resource_root();folder=distribution_dir()
    for name in ("USER_GUIDE.md","MODEL_ALIGNMENT.md","MODEL_SENSOR_INTEGRATION_REPORT.md","EXTRA_TREES_INTEGRATION_VALIDATION.md","rig_extra_trees_conversion.json","rig_extra_trees_feature_parity.json","rig_extra_trees_replay.json","rig_extra_trees_ui.json","rig_extra_trees_package_smoke.json","SCHEMAS.md","PROTOCOL.md","PROVENANCE.json"):
        shutil.copy2(root/"docs"/name,folder/"docs"/name)
    shutil.copytree(root/"docs/model_sensor_integration",folder/"docs/model_sensor_integration",dirs_exist_ok=True)
    shutil.copytree(root/"docs/schemas",folder/"docs/schemas",dirs_exist_ok=True)
    shutil.copy2(root/"README.md",folder/"README.md")
    (folder/"WEIGHTS_README.txt").write_text("Rig Extra Trees v1 original joblib and hash-gated portable NumPy forest are bundled under _internal/checkpoints/rig_extra_trees_v1. The runtime never unpickles joblib. Five older DL checkpoint .pth files remain external: on another PC, put the complete selected_20261217 directory at BearingDiagnostics/weights/selected_20261217. Choose a catalog model and enable Experimental explicitly. Rig Extra Trees was evaluated only on one bearing per class at fixed low motor setting; motor OFF and new bearings/speeds are unvalidated.\n")
    assert not list(folder.rglob("*.pth"))
    archive=root/"dist"/f"BearingDiagnostics-{__version__}-runtime-win-x64.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():z.write(p,Path("BearingDiagnostics")/p.relative_to(folder))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert z.read("BearingDiagnostics/docs/MODEL_SENSOR_INTEGRATION_REPORT.md")== (root/"docs/MODEL_SENSOR_INTEGRATION_REPORT.md").read_bytes()
    report={"version":__version__,"archive":str(archive),"sha256":digest(archive),"bytes":archive.stat().st_size,"exe_sha256":digest(folder/"BearingDiagnostics.exe"),"zip_crc":True,"dl_checkpoint_files_in_archive":0,"rig_model_files_in_archive":2,"weights_location":"rig bundle included; selected_20261217 DL weights remain external; see WEIGHTS_README.txt"}
    (root/"dist"/__version__/"release.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=="__main__":main()
