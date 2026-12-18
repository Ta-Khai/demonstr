import binascii,json,struct,zipfile
from pathlib import Path
import numpy as np,torch
from app.compare import compare_recording
from app.config import resource_root,load_json,digest
from app.sensor import fingerprint,measure_baseline

def main():
 torch.set_num_threads(2);root=resource_root();work=root/"build/model-sensor-compare";work.mkdir(parents=True,exist_ok=True)
 raw=work/"synthetic_transport.stream";frames=[]
 for i in range(1536):
  x=int(100*np.sin(i*.071));z=int(290+40*np.sin(i*.19));x=4200 if i==10 else x
  h=struct.pack("<2sBBIQhhh",b"BD",2,0,i,100000+i*313,x,10,z);frames.append(h+binascii.crc_hqx(h,65535).to_bytes(2,"little"))
 raw.write_bytes(b"".join(frames));cal=load_json(root/"configs/sensor/six_pose_provisional.json")
 baseline_nominal=np.tile(np.array([0.,0.,1.])/np.array(cal["gain"])+cal["offset_g"],(25000,1))
 baseline=measure_baseline(baseline_nominal,cal,mounting_id="SYNTHETIC_AUDIT_ONLY",sequences=np.arange(25000),timestamps_us=np.arange(25000)*313)
 profile={"mode":"vertical","axis":"x","calibration":cal,"baseline":baseline,"mounting_id":baseline["mounting_id"],"mounting_confirmed":True}
 rows=[];path=compare_recording(work,load_json(root/"configs/device/bd_binary_v2.json"),load_json(root/"configs/model/proposed_gasf_cwt.json"),raw,profile,True,rows.append)
 assert len(rows)==10 and sum(r["status"]=="skipped" for r in rows)==5 and sum(r["status"]=="predicted" for r in rows)==5
 assert all(r["window_id"]==1 for r in rows if r["status"]=="skipped")
 assert len({(r["window_id"],r["start_sample"],r["end_sample"]) for r in rows})==2
 meta=load_json(path/"session.json");assert meta["signal_profile"]==profile and meta["raw_sha256"]==digest(raw)
 archive=work/"comparison-export.zip"
 with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
  for file in path.iterdir():
   if file.is_file():z.write(file,file.name)
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None and json.loads(z.read("session.json"))["signal_profile"]==profile
 report={"scope":"Real five checkpoint compare on two synthetic arithmetic windows, not rig data. Injected X saturation must skip all models even when vertical Z looks normal.","session":str(path.relative_to(root)),"rows":len(rows),"skipped":5,"predicted":5,"raw_hash_unchanged":True,"snapshot_export_roundtrip":True,"export_sha256":digest(archive),"window_bounds":sorted({(r["window_id"],r["start_sample"],r["end_sample"]) for r in rows})}
 (root/"docs/model_sensor_integration/compare.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=="__main__":main()
