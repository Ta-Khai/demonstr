"""Sequential/lazy real-model comparison on one immutable signal/window session."""
from copy import deepcopy
import gc
import json
from pathlib import Path
import time
from .config import resource_root,load_json,digest
from .session import Session,write_json
from .features import Features,model_input
from .inference import Inference


def compare_recording(root,device,feature,source,signal_profile=None,experimental=False,progress=None,cancel=None):
    if not experimental:raise ValueError("Explicit Experimental comparison opt-in is required")
    catalog=load_json(resource_root()/"configs/model/catalog.json")
    entries=[e for e in catalog["models"] if e.get("input_type") != "xyz_stats18"]
    manifests=[resource_root()/"configs/model"/e["manifest"] for e in entries]
    for path in manifests:
        f=load_json(path.parent/load_json(path)["feature_config"])
        if (f["window"],f["stride"])!=(feature["window"],feature["stride"]):
            raise ValueError("Compare requires common checkpoint window/stride (1024/512); Apply the catalog feature profile")
    capture=Session(root,device,feature,source,"offline",signal_profile=signal_profile).start()
    while not capture.done.wait(.1):
        if cancel and cancel.is_set():capture.stop()
    if capture.error:raise ValueError(capture.error)
    rows=[json.loads(s) for s in (capture.path/"windows.jsonl").read_text().splitlines()]
    import numpy as np
    signals=np.genfromtxt(capture.path/"signals.csv",delimiter=",",names=True)
    if signals.size==0:raise ValueError("No valid signal samples")
    samples=np.atleast_1d(signals["selected_g"]).astype(np.float32)
    summary={"schema_version":1,"session":capture.id,"source":str(source),"source_sha256":digest(Path(source)),
             "signal_profile":deepcopy(capture.meta["signal_profile"]),"window_policy":"Same accepted signal/index/segment bounds for every model; no resampling",
             "experimental":True,"validation":"rig-domain Unvalidated","catalog":catalog,"models":[],"cancelled":False}
    output=capture.path/"comparison.jsonl"
    with output.open("w",encoding="utf-8") as stream:
        for entry,path in zip(entries,manifests):
            if cancel and cancel.is_set():summary["cancelled"]=True;break
            model=None
            try:
                started=time.perf_counter();model=Inference(path);extract=Features(model.features)
                summary["models"].append({"id":entry["id"],"load_seconds":time.perf_counter()-started,"snapshot":model.snapshot})
                for row in rows:
                    if cancel and cancel.is_set():summary["cancelled"]=True;break
                    result={"model":entry["id"],"name":entry["name"],"window_id":row["window_id"],"segment":row["segment"],"start_sample":row["start_sample"],"end_sample":row["end_sample"]}
                    try:
                        if row["status"] in ("invalid_window","failed","skipped"):
                            result.update(status="skipped",reason=row.get("reason","QC window rejected"))
                        else:
                            raw=samples[row["start_sample"]-1:row["end_sample"]];start=time.perf_counter()
                            tensor=model_input(extract(raw),model.features,raw);prediction=model.predict(tensor)
                            result.update(status="predicted",prediction=prediction,processing_ms=(time.perf_counter()-start)*1000)
                    except Exception as e:result.update(status="error",reason=str(e))
                    stream.write(json.dumps(result)+"\n");stream.flush()
                    if progress:progress(result)
            except Exception as e:
                error={"model":entry["id"],"name":entry["name"],"status":"error","reason":str(e),"window_id":None}
                stream.write(json.dumps(error)+"\n");stream.flush();summary["models"].append(error)
                if progress:progress(error)
            finally:
                del model;gc.collect()
    summary["comparison_sha256"]=digest(output)
    write_json(capture.path/"comparison.json",summary)
    return capture.path
