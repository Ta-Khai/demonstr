import json,os,time
from pathlib import Path
os.environ["QT_QPA_PLATFORM"]="offscreen"
import torch
from PySide6.QtWidgets import QApplication
from app.config import resource_root,load_json,digest
from app.inference import Inference
from app.ui import MainWindow
from app.session import Session

def main():
 torch.set_num_threads(2);root=resource_root();out=root/"docs/model_sensor_integration";work=root/"build/integration-single";source=root/"recordings/calibration/validation_chip_down_20261216T171536Z/raw.stream";before=digest(source)
 q=QApplication([]);w=MainWindow(work);w.resize(1366,697);w.show();model=Inference(root/"configs/model/selected/EXP0054.manifest.json");w.model=model;w.feature=model.features;w.device=load_json(root/"configs/device/bd_binary_v2.json");w.mode.setCurrentText("Offline analysis");w.set_source(source);w.experimental_enabled=True
 profile={"mode":"calibrated","axis":"z","calibration":load_json(root/"configs/sensor/six_pose_provisional.json")};w.signal_profile=profile;w.refresh_signal_label()
 s=Session(work,w.device,w.feature,source,"offline",model,True,signal_profile=profile);w.session=s.start()
 end=time.perf_counter()+90
 while not s.done.is_set() and time.perf_counter()<end:q.processEvents();time.sleep(.02)
 assert s.done.is_set() and not s.error and s.counts["predicted"]>0
 w.poll();q.processEvents();w.grab().save(str(out/"single_static_real_checkpoint.png"));assert w.displayed_packet["row"]["prediction"]["validation"]=="Experimental / Unvalidated"
 w.select_window(0,0)
 end=time.perf_counter()+5
 while w.window_loading and time.perf_counter()<end:q.processEvents();w.poll();time.sleep(.02)
 assert w.displayed_packet["row"]["window_id"]==1
 w.grab().save(str(out/"single_static_history.png"));assert digest(source)==before
 report={"scope":"Actual saved static chip-down bytes with real EXP0054 and provisional calibrated Z; arithmetic/software UI test, not labeled rig classification","source_sha256":before,"session":str(s.path.relative_to(root)),"counts":dict(s.counts),"model":model.snapshot,"history_window":w.displayed_packet["row"]["window_id"],"signal_snapshot":s.meta["signal_profile"],"physical_port_opened":False}
 (out/"single-static.json").write_text(json.dumps(report,indent=2));w.close();q.processEvents();print(json.dumps({"counts":dict(s.counts),"history_window":1,"source_unchanged":True}))
if __name__=="__main__":main()
