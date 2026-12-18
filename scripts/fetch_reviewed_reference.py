import subprocess, json, shlex, hashlib
from pathlib import Path
base="/home/dunam/Documents/DoAnTotNghiep/Bearing_GAF_HybridDL"
files=["src/models.py","src/features.py","src/prepare_data.py","src/data_loader.py","src/attention_modules.py","src/zhou_cnn_vit.py","src/wdcnn.py","src/fca_resnet.py","src/train.py","src/evaluate.py","src/raw1d_memory.py","configs/config.yaml"]
code="from pathlib import Path; import json,subprocess; b=Path("+repr(base)+"); fs="+repr(files)+"; print(json.dumps({'reviewed_implementation_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=b,text=True).strip(),'files':{f:(b/f).read_text() for f in fs}}))"
cmd=["ssh","-i",str(Path.home()/".ssh/pc_cua_du_inventory_ed25519"),"-o","BatchMode=yes","-o","ConnectTimeout=15","dunam@pc-cua-du","python3 -c "+shlex.quote(code)]
r=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",timeout=60);r.check_returncode();data=json.loads(r.stdout)
out=Path("inputs/reviewed_reference_20261217");out.mkdir(parents=True,exist_ok=True);hashes={}
for name,text in data.pop("files").items():
 p=out/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(text.encode());hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
data.update(source_root=base,source_sha256=hashes,training_revision_status="unknown")
(out/"provenance.json").write_text(json.dumps(data,indent=2));print(json.dumps(data,indent=2))
