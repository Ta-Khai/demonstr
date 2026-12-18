import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.config import digest, load_json, resource_root
from app.inference import Inference
from app.rig_features import FEATURE_NAMES, xyz_features, signed_z
from app.rig_qc import RigGate
from app.sensor import measure_baseline
from app.session import Session

ROOT = resource_root()
MANIFEST = ROOT / "configs/model/rig_extra_trees_v1/manifest.json"


def fake_window(start=1, end=1024, *, x_warning=False, z_range=False):
    flags = np.zeros((1024, 3), dtype=bool)
    flags[20, 0] = x_warning
    flags[30, 2] = z_range
    return SimpleNamespace(start_sample=start, end_sample=end, clipped=z_range,
                           range_flags=flags, raw=np.linspace(-.5, .5, 1024, dtype=np.float32))


def test_frozen_feature_order_and_signed_z_formula():
    assert len(FEATURE_NAMES) == 18 and FEATURE_NAMES[0] == "x_ac_rms" and FEATURE_NAMES[-1] == "z_near_range_fraction"
    nominal = np.zeros((1024, 3), dtype=np.float64)
    nominal[0, 0] = 15.84
    corrected = np.column_stack((np.arange(1024), np.arange(1024)*2, np.arange(1024)*3)).astype(float)
    vector = xyz_features(corrected, nominal)
    assert vector.shape == (18,) and vector[5] == pytest.approx(1/1024)
    assert vector[11] == vector[17] == 0
    assert signed_z([0, 0, -.7], {"unit_vector": [0, 0, -1], "mean_g": [0, 0, -.9]}) == pytest.approx(-.2)
    with pytest.raises(ValueError, match="1024"):
        xyz_features(corrected[:10], nominal[:10])


def test_rig_model_is_hash_gated_and_has_only_three_classes(tmp_path):
    model = Inference(MANIFEST)
    assert model.backend_type == "rig_extra_trees_v1" and model.labels == ["IR", "Normal", "OR"]
    result = model.predict(np.zeros(18))
    assert set(result["probabilities"]) == {"IR", "Normal", "OR"}
    assert "B" not in result["probabilities"]
    manifest = load_json(MANIFEST)
    manifest["portable_forest"] = str((MANIFEST.parent / manifest["portable_forest"]).resolve())
    manifest["original_joblib"] = str((MANIFEST.parent / manifest["original_joblib"]).resolve())
    manifest["preview_config"] = str((MANIFEST.parent / manifest["preview_config"]).resolve())
    manifest["portable_sha256"] = "0"*64
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="SHA256"):
        Inference(path)


def test_rig_gate_requires_future_samples_and_status_and_preserves_xy_warning():
    gate = RigGate()
    gate.status(0, {"queue_drops": 0})
    gate.offer(fake_window(x_warning=True), 0)
    assert gate.ready(2047) == []
    gate.status(2047, {"queue_drops": 0})
    ready = gate.ready(2047)
    assert len(ready) == 1 and ready[0]["xy_warning"] and not ready[0]["reasons"]
    gate.offer(fake_window(513, 1536), 0)
    gate.fault(2000, "sequence_gap")
    gate.status(3000, {"queue_drops": 0})
    rejected = gate.ready(3000)
    assert len(rejected) == 1 and "sequence_gap" in rejected[0]["reasons"]
    gate.offer(fake_window(3001, 4024, z_range=True), 0)
    assert any("Z near range" in r for r in gate.finish()[0]["reasons"])


def test_status_interval_quarantines_pending_and_pending_is_bounded():
    gate = RigGate(max_pending=1)
    gate.status(100, {"overrun_observations": 0, "queue_drops": 0})
    gate.offer(fake_window(101,1124), 0)
    gate.status(2200, {"overrun_observations": 1, "queue_drops": 0})
    rejected = gate.ready(2200)
    assert rejected and "Device status interval" in rejected[0]["reasons"][0]
    gate.offer(fake_window(2201,3224), 0)
    evicted = gate.offer(fake_window(2713,3736), 0)
    assert "queue limit" in evicted["reasons"][-1]


def test_rig_replay_requires_exact_xyz_csv_and_matching_raw(tmp_path):
    calibration = load_json(ROOT / "configs/sensor/six_pose_provisional.json")
    device = load_json(ROOT / "configs/device/bd_binary_v2.json")
    samples = np.tile([0., 0., -.98], (25000, 1))
    samples[:, 2] += .001*np.sin(np.arange(len(samples))*.1)
    baseline = measure_baseline(samples, calibration, mounting_id="test-rig",
                                sequences=np.arange(len(samples)), timestamps_us=np.arange(len(samples))*313)
    profile = {"mode": "vertical", "calibration": calibration, "baseline": baseline,
               "mounting_id": "test-rig", "mounting_confirmed": True}
    model = Inference(MANIFEST)
    csv_path = tmp_path / "signals.csv"
    csv_path.write_text("sample,t_us,ax_g,ay_g,az_g\n1,0,0,0,-1\n")
    with pytest.raises(ValueError, match="18-column"):
        Session(tmp_path, device, model.features, csv_path, model=model, signal_profile=profile)
    mat = tmp_path / "one_axis.mat"
    mat.write_bytes(b"unit only")
    with pytest.raises(ValueError, match="simultaneous XYZ"):
        Session(tmp_path, device, model.features, mat, model=model, signal_profile=profile)
    csv_path.write_text("sample,t_us,seq,nominal_x_g,nominal_y_g,nominal_z_g,corrected_x_g,corrected_y_g,corrected_z_g,selected_g,clipped_xyz,range_x,range_y,range_z,impossible_raw_code_or_nonfinite,xy_range_warning,z_calibrated_g,z_signed_residual_g\n")
    (tmp_path / "raw.stream").write_bytes(b"")
    session = Session(tmp_path, device, model.features, csv_path, model=model, signal_profile=profile)
    try:
        assert Path(session.source) == tmp_path / "raw.stream"
        assert session.meta["requested_source"] == str(csv_path)
    finally:
        session.signals.close(); session.results.close(); session.events.close()
