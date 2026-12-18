from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
from app.config import resource_root,load_json
from app.sensor import calibrate,measure_baseline,SignalProcessor,DEFAULT_LIMITS
from app.session import Session
from app.windowing import Windows

ROOT=resource_root()
CAL=load_json(ROOT/"configs/sensor/six_pose_provisional.json")
D=load_json(ROOT/"configs/device/bd_binary_v2.json")


def baseline_data(unit):
    t=np.arange(25000)*313
    corrected=np.array(unit)[None]+.002*np.sin(np.arange(len(t))[:,None]*.2)
    nominal=corrected/np.array(CAL["gain"])+CAL["offset_g"]
    b=measure_baseline(nominal,CAL,mounting_id="unit-test-mount",sequences=np.arange(len(t)),timestamps_us=t)
    return b,nominal,t


@pytest.mark.parametrize("unit", [[1,0,0],[0,0,-1],np.array([1,2,3])/np.sqrt(14)])
def test_signed_projection_rejects_orthogonal_energy(unit):
    b,nominal,t=baseline_data(unit)
    p={"mode":"vertical","calibration":CAL,"baseline":b,"mounting_id":b["mounting_id"],"mounting_confirmed":True}
    processor=SignalProcessor(p,D);u=np.array(b["unit_vector"]);m=np.array(b["mean_g"]);v=np.cross(u,[.2,.4,.8]);v/=np.linalg.norm(v)
    for vertical in (-.1,.1):
        corrected=m+u*vertical+v*.3
        nominal=corrected/np.array(CAL["gain"])+CAL["offset_g"]
        value,_,clipped=processor.transform(nominal)
        assert value==pytest.approx(vertical,abs=1e-12) and not clipped
    changed=deepcopy(p);changed["calibration"]["gain"][0]*=1.01
    with pytest.raises(ValueError,match="baseline"):SignalProcessor(changed,D)


def test_baseline_invalid_motion_gap_clipping_and_vectors():
    b,a,t=baseline_data([0,0,1]);seq=np.arange(len(a))
    for bad in (np.zeros((100,3)),np.full_like(a,np.nan),np.full_like(a,16.)):
        with pytest.raises(ValueError):measure_baseline(bad,CAL,mounting_id="mount",sequences=seq[:len(bad)],timestamps_us=t[:len(bad)])
    seq[15000]+=2
    with pytest.raises(ValueError,match="Discontinuous"):measure_baseline(a,CAL,mounting_id="mount",sequences=seq,timestamps_us=t)
    moved=a.copy();moved[len(a)//2:,0]+=.3
    with pytest.raises(ValueError,match="unstable"):measure_baseline(moved,CAL,mounting_id="mount",sequences=np.arange(len(a)),timestamps_us=t)
    p={"mode":"vertical","calibration":CAL,"baseline":b,"mounting_id":"unit-test-mount","mounting_confirmed":False}
    with pytest.raises(ValueError,match="Confirm"):SignalProcessor(p,D)
    p["mounting_confirmed"]=True;p["baseline"]["mean_g"]=[0,0,0]
    with pytest.raises(ValueError,match="vector"):SignalProcessor(p,D)
    b,_,_=baseline_data([0,0,1]);p["baseline"]=b
    b["metrics"]["duration_s"]=0
    with pytest.raises(ValueError,match="QC"):SignalProcessor(p,D)
    b.pop("metrics")
    with pytest.raises(ValueError,match="QC"):SignalProcessor(p,D)


def test_clipping_on_unselected_axis_survives_projection_window():
    b,a,t=baseline_data([0,0,1]);p={"mode":"vertical","calibration":CAL,"baseline":b,"mounting_id":b["mounting_id"],"mounting_confirmed":True}
    processor=SignalProcessor(p,D);value,_,clip=processor.transform([16.,0.,1.])
    assert clip
    w=Windows(16,16,0,16)
    for i in range(16):result=w.add(i,(0,0,0),i==3)
    assert result.clipped


def test_session_snapshots_signal_and_exports_nominal_corrected_selected(tmp_path):
    from app.protocol import Sample
    f=load_json(ROOT/"configs/model/proposed_gasf_cwt.json")
    profile={"mode":"calibrated","axis":"y","calibration":deepcopy(CAL)}
    s=Session(tmp_path,D,f,"unit only",signal_profile=profile)
    profile["calibration"]["gain"][0]=123
    try:
        s._consume([("sample",Sample(100,(.1,.2,.3),0,0))])
        assert s.meta["signal_profile"]["calibration"]["gain"][0]==CAL["gain"][0]
        s.signals.flush();a=np.genfromtxt(s.path/"signals.csv",delimiter=",",names=True)
        assert float(a["selected_g"])==pytest.approx((.2-CAL["offset_g"][1])*CAL["gain"][1])
        assert float(a["nominal_y_g"])==.2
        loaded=load_json(s.path/"session.json");assert loaded["signal_profile"]["mode"]=="calibrated"
    finally:s.signals.close();s.results.close();s.events.close()


def test_all_selected_manifests_have_verified_unknown_training_provenance():
    catalog=load_json(ROOT/"configs/model/catalog.json")
    dl=[e for e in catalog["models"] if e["id"].startswith("EXP")]
    assert [e["id"] for e in dl]==["EXP0018","EXP0054","EXP0058","EXP0059","EXP0063"]
    for e in dl:
        m=load_json(ROOT/"configs/model"/e["manifest"])
        assert m["training_revision_status"]=="unknown" and m["reviewed_implementation_revision"]
        assert m["label_order"]==["Normal","B","IR","OR"]


def test_raw1d_normalization_and_fca_jet_are_applied_exactly_once():
    import torch
    from app.features import Features,model_input,normalize
    from app.vendor.fca_resnet import JetColormap
    f=load_json(ROOT/"configs/model/selected/EXP0059.features.json")
    raw=np.sin(np.arange(1024)*.17).astype(np.float32);preview=Features(f)(raw)
    np.testing.assert_array_equal(model_input(preview,f,raw),normalize(raw)[None])
    gadf=load_json(ROOT/"configs/model/selected/EXP0063.features.json")
    np.testing.assert_array_equal(model_input(preview,gadf,raw),preview[1:2])
    x=torch.tensor([[[[-1.,0.,1.]]]])
    expected=torch.tensor([[[[-1.,0.,0.]], [[-1.,1.,-1.]], [[0.,0.,-1.]]]])
    torch.testing.assert_close(JetColormap()(x),expected)


def test_selected_loader_rejects_hash_and_feature_tampering(tmp_path):
    from app.inference import Inference
    m=load_json(ROOT/"configs/model/selected/EXP0018.manifest.json")
    base=ROOT/"configs/model/selected"
    for field in ("checkpoint","feature_config","transfer_manifest","run_config"):
        m[field]=str((base/m[field]).resolve())
    path=tmp_path/"manifest.json";bad=deepcopy(m);bad["sha256"]="0"*64;path.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match="SHA256"):Inference(path)
    f=load_json(base/"EXP0018.features.json");f["training_fs_hz"]=3200
    fp=tmp_path/"features.json";fp.write_text(json.dumps(f));m["feature_config"]=str(fp);path.write_text(json.dumps(m))
    with pytest.raises(ValueError,match="companion run"):Inference(path)


def test_sensor_and_compare_dialog_have_reachable_footer_and_no_auto_optin(tmp_path):
    from PySide6 import QtWidgets as W
    from app.ui import MainWindow
    from app.integration_ui import SensorSetup,CompareDialog
    q=W.QApplication.instance() or W.QApplication([]);w=MainWindow(tmp_path);w.show();q.processEvents()
    assert w.catalog.count()==7 and w.signal_profile is None
    for cls in (SensorSetup,CompareDialog):
        d=cls(w);d.resize(600,440);d.show();q.processEvents()
        if cls is SensorSetup:assert not d.confirm.isChecked() and d.rect().contains(d.apply.mapTo(d,d.apply.rect().bottomRight()))
        else:assert not d.opt.isChecked() and d.rect().contains(d.start.mapTo(d,d.start.rect().bottomRight()))
        d.reject()
    w.close()


def test_sensor_paths_restore_but_active_calibration_and_baseline_do_not(tmp_path):
    from PySide6 import QtWidgets as W
    from app.ui import MainWindow
    from app.integration_ui import SensorSetup
    q=W.QApplication.instance() or W.QApplication([]);w=MainWindow(tmp_path);w.device=deepcopy(D)
    d=SensorSetup(w);d.mode.setCurrentIndex(1);d.confirm.setChecked(True);d.apply_clicked()
    assert w.signal_profile["mode"]=="calibrated"
    assert load_json(tmp_path/"settings/sensor_setup.json")["calibration_path"].endswith("six_pose_provisional.json")
    d.reject();w.close();q.processEvents()
    restarted=MainWindow(tmp_path);assert restarted.signal_profile is None and not restarted.experimental_enabled
    again=SensorSetup(restarted);assert again.mode.currentIndex()==0 and not again.confirm.isChecked() and not again.baseline.text()
    again.reject();restarted.close()


def test_compare_fault_isolation_cancel_and_explicit_optin(tmp_path,monkeypatch):
    import threading
    import app.compare as comp
    f=load_json(ROOT/"configs/model/proposed_gasf_cwt.json");device=load_json(ROOT/"configs/device/legacy_adxl345.json")
    source=tmp_path/"unit.stream";source.write_text("".join(f"{i*500},{np.sin(i*.17)},0,0\n" for i in range(1536)))
    with pytest.raises(ValueError,match="opt-in"):comp.compare_recording(tmp_path,device,f,source,experimental=False)
    assert not (tmp_path/"recordings").exists()
    class Probe:
        def __init__(self,path):
            if "EXP0058" in path.name:raise ValueError("unit-only model load fault")
            manifest=load_json(path);self.features=load_json(path.parent/manifest["feature_config"]);self.snapshot={"unit_test_only":True}
        def predict(self,tensor):return {"class":"Normal","logits":[0,0,0,0],"probabilities":{"Normal":.25,"B":.25,"IR":.25,"OR":.25},"validation":"unit_test_only"}
    monkeypatch.setattr(comp,"Inference",Probe)
    path=comp.compare_recording(tmp_path,device,f,source,experimental=True)
    rows=[json.loads(s) for s in (path/"comparison.jsonl").read_text().splitlines()]
    assert len(rows)==9 and sum(r["status"]=="error" for r in rows)==1 and sum(r["status"]=="predicted" for r in rows)==8
    assert "unit-only model load fault" in next(r["reason"] for r in rows if r["status"]=="error")
    stop=threading.Event()
    path=comp.compare_recording(tmp_path,device,f,source,experimental=True,progress=lambda r:stop.set(),cancel=stop)
    assert load_json(path/"comparison.json")["cancelled"]
    assert len((path/"comparison.jsonl").read_text().splitlines())==1


def test_dialog_workers_can_restart_after_cancel_without_opening_hardware(tmp_path,monkeypatch):
    import time
    from PySide6 import QtWidgets as W
    from app.ui import MainWindow
    from app.integration_ui import SensorSetup,CompareDialog
    import app.baseline_capture as baseline
    import app.compare as compare
    q=W.QApplication.instance() or W.QApplication([]);w=MainWindow(tmp_path);w.device=deepcopy(D);w.set_source(ROOT/"esp32_capture_921600.txt")
    calls=[]
    def never_capture(*args,**kwargs):
        assert not kwargs["cancel"].is_set();calls.append("baseline");raise ValueError("unit only; no serial opened")
    monkeypatch.setattr(baseline,"capture_baseline",never_capture)
    monkeypatch.setattr(W.QMessageBox,"question",lambda *a:W.QMessageBox.StandardButton.Yes)
    d=SensorSetup(w);d.mount.setText("unit");d.confirm.setChecked(True);d.cancel.set();d.measure_clicked()
    end=time.perf_counter()+3
    while d.busy and time.perf_counter()<end:q.processEvents();d.poll();time.sleep(.01)
    assert calls==["baseline"] and not d.busy and w.signal_profile is None
    d.reject()
    def never_compare(*args):
        assert not args[-1].is_set();calls.append("compare");raise ValueError("unit only")
    monkeypatch.setattr(compare,"compare_recording",never_compare)
    c=CompareDialog(w);c.opt.setChecked(True);c.cancel.set();c.run()
    end=time.perf_counter()+3
    while c.busy and time.perf_counter()<end:q.processEvents();c.poll();time.sleep(.01)
    assert calls==["baseline","compare"] and not c.busy
    c.reject();w.close()
