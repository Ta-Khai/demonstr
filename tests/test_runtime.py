import json
from pathlib import Path
import time
import numpy as np
import pytest
from app.config import load_json, resource_root
from app.session import Session

ROOT = resource_root()
D = load_json(ROOT/"configs/device/legacy_adxl345.json")
F = load_json(ROOT/"configs/model/zip_preview.json")


def test_serial_disconnect_is_error_and_stale(tmp_path, monkeypatch):
    import app.session as mod
    class Disconnected:
        in_waiting = 8192
        def __init__(self, *a, **kw):
            self.first = True
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass
        def read(self, n):
            if self.first:
                self.first = False
                return b"".join(f"{i*500},{i%7},1,2\n".encode() for i in range(1024))
            raise OSError("test-only disconnected transport")
    monkeypatch.setattr(mod.serial, "Serial", Disconnected)
    s = Session(tmp_path, D, F, "TEST_ONLY", "serial").start()
    assert s.done.wait(10)
    assert "disconnected" in s.error
    assert s.latest["stale"] is True
    assert s.state == "Disconnected"
    assert s.meta["finished_utc"]


def test_serial_timeout_without_data(tmp_path, monkeypatch):
    import app.session as mod
    class Silent:
        in_waiting = 0
        def __init__(self, *a, **kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass
        def read(self, n):
            time.sleep(.005)
            return b""
    monkeypatch.setattr(mod.serial, "Serial", Silent)
    s = Session(tmp_path, dict(D, timeout_s=.03), F, "TEST_ONLY", "serial").start()
    assert s.done.wait(5)
    assert "timeout" in s.error
    assert s.latest is None


def test_ui_start_stop_config_lock_and_no_fake_prediction(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from app.ui import MainWindow
    q = QApplication.instance() or QApplication([])
    w = MainWindow(tmp_path)
    w.set_source(ROOT/"esp32_capture_921600.txt")
    monkeypatch.setattr(w, "specimen_dialog", lambda: {"true_label": "unknown"})
    w.start_stop()
    assert w.start_button.text() == "Stop"
    assert all(not control.isEnabled() for control in w.mutable)
    w.start_stop()
    assert w.session.done.wait(10)
    w.poll()
    assert w.start_button.isEnabled()
    assert w.start_button.text() == "Start"
    assert all(control.isEnabled() for control in w.mutable)
    assert w.model is None
    assert not w.session.votes
    assert w.status.text() == "Stopped"
    w.close()


def test_disabled_experimental_gate_never_invokes_model(tmp_path):
    class GuardModel:
        features = F
        snapshot = {"test_only": True}
        def predict(self, tensor):
            raise AssertionError("Model must not be called while experimental is disabled")
    s = Session(tmp_path, D, F, ROOT/"esp32_capture_921600.txt", model=GuardModel()).start()
    assert s.done.wait(15)
    assert not s.error
    assert not s.votes
    assert all(r["reason"] == "Experimental inference disabled" for r in s.history)


def test_evaluation_retains_absent_class_and_ties(tmp_path):
    from scripts.evaluate_sessions import evaluate
    paths = []
    for i, truth in enumerate(("Normal", "IR")):
        path = tmp_path/str(i)
        path.mkdir()
        (path/"session.json").write_text(json.dumps({"id": str(i), "finished_utc": "test-only", "summary": {},
            "specimen": {"true_label": truth, "evaluation_split": "held-out evaluation"},
            "model": {"manifest": {"label_order": ["Normal", "B", "IR", "OR"], "sha256": "test-only"}, "feature_config": F}}))
        rows = [{"status": "predicted", "prediction": {"class": x}} for x in ("IR", "OR")]
        (path/"windows.jsonl").write_text("\n".join(json.dumps(x) for x in rows))
        paths.append(path)
    report = evaluate(paths)
    assert report["per_class"]["B"]["status"] == "not evaluated"
    assert report["per_class"]["IR"]["window_recall"] == .5
    assert all(s["session_correct"] is None for s in report["sessions"])
    assert report["window_confusion_matrix_rows_true_columns_predicted"][0] == [0, 0, 1, 1]


def test_checkpoint_rejects_pickle_objects_and_partial_state(tmp_path):
    from datetime import datetime
    import pickle
    import torch
    from app.inference import Inference
    from app.config import digest
    feature_path = tmp_path/"features.json"
    feature_path.write_text(json.dumps(F))
    weights = tmp_path/"weights.pth"
    manifest = load_json(ROOT/"configs/model/checkpoint_manifest.example.json")
    manifest.update(checkpoint="weights.pth", feature_config="features.json", input_type="gasf_gadf_cwt", labels_confirmed=True,
                    source_revision="unit-test-only", provenance="Unit test rejection fixtures; not a real run")
    path = tmp_path/"manifest.json"
    torch.save({"unsafe_metadata": datetime(2026, 12, 6)}, weights)
    manifest["sha256"] = digest(weights)
    path.write_text(json.dumps(manifest))
    with pytest.raises(pickle.UnpicklingError):
        Inference(path)
    torch.save({"unexpected": torch.tensor([1.0])}, weights)
    manifest["sha256"] = digest(weights)
    path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="Missing key"):
        Inference(path)


def test_historical_window_selection_matches_its_recorded_raw(tmp_path):
    from PySide6.QtWidgets import QApplication
    from app.ui import MainWindow
    from app.features import Features
    q = QApplication.instance() or QApplication([])
    w = MainWindow(tmp_path)
    w.session = Session(tmp_path, D, F, ROOT/"esp32_capture_921600.txt").start()
    assert w.session.done.wait(15)
    w.poll()
    assert w.displayed_packet["row"]["window_id"] == 18
    w.select_window(0, 0)
    deadline = time.perf_counter()+10
    while w.mailbox.empty() and time.perf_counter() < deadline:
        time.sleep(.01)
    w.poll()
    assert w.displayed_packet["row"]["window_id"] == 1
    original = np.loadtxt(ROOT/"esp32_capture_921600.txt", delimiter=",")[:1024, 1].astype(np.float32)
    np.testing.assert_array_equal(w.displayed_packet["raw"], original)
    np.testing.assert_array_equal(w.displayed_packet["tensor"], Features(F)(original))
    assert "Stale" not in w.window_label.text()
    assert "History · Window 1" in w.status.text()
    assert not w.follow.isChecked()
    w.close()
