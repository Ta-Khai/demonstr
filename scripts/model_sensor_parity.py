"""Independent reviewed-source runner vs app, sequential real-weight parity."""
import ast, gc, importlib.util, json, sys, time, types
from pathlib import Path
from typing import Optional
import numpy as np
import torch, pywt, psutil
from app.config import resource_root,load_json,digest
from app.features import Features,model_input
from app.inference import Inference
from app.vendor import registry

def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def main():
 torch.set_num_threads(2);root=resource_root();ref=root/"inputs/reviewed_reference_20261217";src=ref/"src"
 stub=types.ModuleType("data_loader")
 for k in ("GAF_FUSION_INPUT_TYPES","INPUT_TYPE_LABELS","composite_channels","is_composite_input_type"):setattr(stub,k,getattr(registry,k))
 stub.INPUT_TYPE_LABELS=registry.Labels(dict(registry.INPUT_TYPE_LABELS,raw1d="Raw 1D"))
 sys.modules["data_loader"]=stub
 for name in ("zhou_cnn_vit","attention_modules","wdcnn","fca_resnet"):module(name,src/(name+".py"))
 models=module("reviewed_reference_models",src/"models.py");features=module("reviewed_reference_features",src/"features.py")
 wanted={"normalize_per_window","build_cwt_scales","create_cwt"};tree=ast.parse((src/"prepare_data.py").read_text());ns={"np":np,"torch":torch,"F":torch.nn.functional,"pywt":pywt,"Optional":Optional}
 exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted],type_ignores=[]),"reviewed_preprocessing","exec"),ns)
 out=root/"docs/model_sensor_integration";out.mkdir(exist_ok=True,parents=True);rows=[]
 windows=[(np.sin(np.arange(1024)*.071)+.3*np.cos(np.arange(1024)**1.12*.11)+np.arange(1024)/900).astype(np.float32),(np.sin(np.arange(1024)*.31)*np.linspace(.1,1,1024)).astype(np.float32)]
 for entry in (e for e in load_json(root/"configs/model/catalog.json")["models"] if e["input_type"] != "xyz_stats18"):
  start=time.perf_counter();path=root/"configs/model"/entry["manifest"];m=load_json(path);app=Inference(path);loaded=time.perf_counter()-start
  import yaml
  cfg=yaml.safe_load((path.parent/m["run_config"]).read_text());reference=models.build_model(dict(cfg,model=dict(cfg["model"],pretrained=False))).eval()
  state=torch.load(path.parent/m["checkpoint"],map_location="cpu",weights_only=True,mmap=True);reference.load_state_dict(state,strict=True);del state
  results=[]
  for index,raw in enumerate(windows):
   norm=ns["normalize_per_window"](raw[None]);f=app.features;v=dict(f["cwt"],sampling_rate=f["training_fs_hz"]);v["scales_array"]=ns["build_cwt_scales"](v)
   cwt=ns["create_cwt"](norm,v,224);input_ref=torch.from_numpy(norm[:,None]) if m["input_type"]=="raw1d" else features.FeatureExtractor(1024,224)(norm,m["input_type"],torch.from_numpy(cwt))
   preview=Features(f)(raw);input_app=model_input(preview,f,raw);input_error=float(np.max(np.abs(input_app-input_ref.numpy()[0])))
   t=time.perf_counter();prediction=app.predict(input_app);elapsed=time.perf_counter()-t
   with torch.inference_mode():r=reference(input_ref).numpy()[0]
   a=np.array(prediction["logits"]);probs=torch.from_numpy(r).softmax(0).numpy();p=np.array(list(prediction["probabilities"].values()))
   absolute=float(np.max(np.abs(a-r)));relative=float(np.max(np.abs(a-r)/np.maximum(np.abs(r),1e-6)))
   np.testing.assert_allclose(input_app,input_ref.numpy()[0],atol=2e-6,rtol=1e-6);np.testing.assert_allclose(a,r,atol=2e-5,rtol=2e-5);np.testing.assert_allclose(p,probs,atol=2e-6,rtol=2e-5)
   results.append({"window":index,"input_shape":list(input_app.shape),"input_max_abs":input_error,"logit_max_abs":absolute,"logit_max_relative":relative,"probability_max_abs":float(np.max(np.abs(p-probs))),"inference_ms":elapsed*1000,"rss_mb":psutil.Process().memory_info().rss/2**20,"logits":a.tolist(),"probabilities":prediction["probabilities"]})
  row={"id":entry["id"],"model":m["architecture"],"strict_load":True,"weights_sha256":m["sha256"],"load_seconds":loaded,"parameters":sum(p.numel() for p in app.model.parameters()),"results":results};rows.append(row);print(json.dumps(row),flush=True)
  (out/"parity.json").write_text(json.dumps({"scope":"Two nonconstant synthetic arithmetic audit windows; real weights, CPU/eval, no augmentation; not classification effectiveness","torch":torch.__version__,"numpy":np.__version__,"pywavelets":pywt.__version__,"dtype":"float32","tolerances":{"features_atol":2e-6,"logits_atol":2e-5,"logits_rtol":2e-5,"probabilities_atol":2e-6,"rationale":"Float32 CPU operator/resize rounding; tight bounds, not rig acceptance thresholds"},"reviewed_source":load_json(ref/"provenance.json"),"models":rows},indent=2))
  del app,reference;gc.collect()
if __name__=="__main__":main()
