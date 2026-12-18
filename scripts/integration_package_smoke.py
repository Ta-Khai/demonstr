"""Packaged 0.4 integration evidence, real weights, synthetic audit transport only."""
import json
import os
from pathlib import Path
import subprocess
import uuid
from app.config import resource_root,load_json,digest
from scripts.release_paths import distribution_dir


def main():
    root=resource_root();folder=distribution_dir();exe=folder/"BearingDiagnostics.exe";work=root/"build/integration-package-smoke"/uuid.uuid4().hex[:8];work.mkdir(exist_ok=True,parents=True)
    env={k.upper():v for k,v in os.environ.items()}
    for k in ("PYTHONHOME","PYTHONPATH","VIRTUAL_ENV","CONDA_PREFIX","QT_PLUGIN_PATH","QT_QPA_PLATFORM_PLUGIN_PATH"):env.pop(k,None)
    windows=env.get("SYSTEMROOT","C:/Windows");env["PATH"]=str(Path(windows)/"System32")+";"+windows
    rows=[]
    def run(args,expected=0):
        result=subprocess.run([str(exe),*map(str,args)],cwd=folder,env=env,timeout=120)
        assert result.returncode==expected,(args,result.returncode)
        rows.append({"arguments":list(map(str,args)),"returncode":result.returncode,"expected":expected})
    run(["--integration-smoke",root/"docs/model_sensor_integration/ui_packaged","--data-root",work/"ui"])
    for stage in ("apply","restore"):run(["--settings-smoke",stage,"--data-root",work/"settings-smoke-isolated"])
    models=[];source=root/"build/model-sensor-compare/synthetic_transport.stream"
    for item in (e for e in load_json(root/"configs/model/catalog.json")["models"] if e["input_type"] != "xyz_stats18"):
        data=work/item["id"];manifest=folder/"_internal/configs/model"/item["manifest"]
        run(["--analyze",source,"--device",folder/"_internal/configs/device/bd_binary_v2.json","--manifest",manifest,"--experimental","--data-root",data])
        session=sorted((data/"recordings").glob("*/session.json"))[-1];s=load_json(session)
        assert s["summary"]["counts"]["predicted"]==1 and s["summary"]["counts"]["invalid_window"]==1
        assert s["raw_sha256"]==digest(source) and s["model"]["manifest"]["training_revision_status"]=="unknown"
        models.append({"id":item["id"],"counts":s["summary"]["counts"],"source_raw_sha256":s["raw_sha256"],"session":str(session.relative_to(root)),"strict_loaded":True})
    run(["--analyze",source,"--manifest",folder/"_internal/configs/model/checkpoint_manifest.example.json","--data-root",work/"reject"],1)
    report={"exe_sha256":digest(exe),"scope":"Developer Windows; Python removed from PATH; packaged Qt offscreen, real checkpoint loading/inference on synthetic arithmetic transport, not rig classification. Single original weights directory, no copied weights.","runs":rows,"models":models}
    (root/"docs/model_sensor_integration/package-smoke.json").write_text(json.dumps(report,indent=2));print(json.dumps({"models":len(models),"all_passed":True,"exe_sha256":report["exe_sha256"]}))


if __name__=="__main__":main()
