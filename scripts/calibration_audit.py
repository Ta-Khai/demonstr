import json
from pathlib import Path
import numpy as np
from app.config import resource_root,load_json,digest
from app.sensor import calibrate,DEFAULT_LIMITS

def main():
 root=resource_root();base=root/"recordings/calibration";old=load_json(base/"six_pose_preliminary_20261216.json");means={};hashes={}
 for label,item in old["poses"].items():
  folder=root/item["folder"];a=np.loadtxt(folder/"samples.csv",delimiter=",",skiprows=1);a=a[(a[:,0]>=2)&(a[:,6]==0)];means[label]=a[:,2:5].mean(0)
  for name in ("samples.csv","summary.json","raw.stream"):hashes[str((folder/name).relative_to(root))]=digest(folder/name)
 offset=np.array([(means["plus_"+axis][i]+means["minus_"+axis][i])/2 for i,axis in enumerate("xyz")]);gain=np.array([2/(means["plus_"+axis][i]-means["minus_"+axis][i]) for i,axis in enumerate("xyz")])
 np.testing.assert_allclose(offset,old["offset_nominal_g"],atol=1e-12);np.testing.assert_allclose(gain,old["gain_multiplier"],atol=1e-12)
 profile={"schema_version":1,"id":"six_pose_provisional_20261216","status":"provisional","input_units":"nominal_g","axis_order":["x","y","z"],"offset_g":offset.tolist(),"gain":gain.tolist(),"sensor_id":"unknown","firmware_id":"bearing-fifo-0.1.0","device":load_json(root/"configs/device/bd_binary_v2.json"),"date":"2026-12-16 UTC / 2026-12-17 local validation","method":old["method"],"source_sha256":hashes,"limitations":old["limits"],"independent_validations":[]}
 results=[]
 for folder in sorted(base.glob("validation*")):
  summary=load_json(folder/"summary.json");a=np.loadtxt(folder/"samples.csv",delimiter=",",skiprows=1);a=a[(a[:,0]>=2)&(a[:,6]==0)];corr=calibrate(a[:,2:5],profile);m=corr.mean(0);error=float(abs(np.linalg.norm(m)-summary["corrected_mean_norm_g"]));assert error<1e-10
  result={"folder":str(folder.relative_to(root)),"samples":len(a),"mean_norm_g":float(np.linalg.norm(m)),"summary_abs_error":error,"source_sha256":{n:digest(folder/n) for n in ("samples.csv","raw.stream","summary.json")}}
  if "tilted" in folder.name:
   b=corr[(a[:,0]>=2)&(a[:,0]<6)].mean(0);check=corr[a[:,0]>=6];v=check.mean(0);angle=float(np.degrees(np.arccos(np.clip(np.dot(b,v)/np.linalg.norm(b)/np.linalg.norm(v),-1,1))));result.update(check_selection="host_elapsed_s >= 6 through recorded end; summary 12s endpoint rounded",direction_change_deg=angle,summary_angle_abs_error=abs(angle-summary["direction_change_degrees"]));assert result["summary_angle_abs_error"]<1e-7
  results.append(result)
 profile["independent_validations"]=results;out=root/"configs/sensor";out.mkdir(exist_ok=True);(out/"six_pose_provisional.json").write_text(json.dumps(profile,indent=2));(out/"baseline_limits.json").write_text(json.dumps(DEFAULT_LIMITS,indent=2))
 docs=root/"docs/model_sensor_integration";docs.mkdir(exist_ok=True,parents=True);(docs/"calibration.json").write_text(json.dumps({"offset_abs_error":float(np.max(abs(offset-np.array(old["offset_nominal_g"])))),"gain_abs_error":float(np.max(abs(gain-np.array(old["gain_multiplier"])))),"validations":results,"scope":"Static only; no validation fitting; no mounted rig baseline produced"},indent=2));print(json.dumps(results,indent=2))
if __name__=="__main__":main()
