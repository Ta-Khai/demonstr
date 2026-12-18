"""UI behavior against real capture data; no fabricated model results in app screenshots."""
import json
import time
from pathlib import Path
import numpy as np
from PySide6 import QtWidgets as W
from app.config import load_json, resource_root, digest
from app.session import Session
from app.ui import MainWindow, Plot, PredictionView

ROOT = resource_root()

def app_window(tmp_path):
    qt = W.QApplication.instance() or W.QApplication([])
    window = MainWindow(tmp_path)
    window.show()
    qt.processEvents()
    return qt, window

def pump(qt, seconds=.1):
    until = time.perf_counter()+seconds
    while time.perf_counter() < until:
        qt.processEvents()
        time.sleep(.005)

def test_mode_source_controls_and_compact_monitor(tmp_path):
    q, w = app_window(tmp_path)
    for mode in ("Replay", "Offline analysis", "Serial", "Replay"):
        w.mode.setCurrentText(mode)
        pump(q)
        assert w.port.isVisible() == (mode == "Serial")
        assert w.refresh.isVisible() == (mode == "Serial")
        assert w.browse.isVisible() == (mode != "Serial")
    assert w.file.text() == "esp32_capture_921600.txt"
    assert w.file.toolTip() == w.source_path
    assert w.raw_mode.currentText() == "Window"
    assert len(w.monitor.findChildren(Plot)) == 1
    assert not w.table.isVisible()
    labels = [x.text() for x in w.monitor.findChildren(W.QLabel)]
    assert not any("Training rate" in x or "Displayed result age" in x for x in labels)
    w.close()

def test_feature_square_resize_scroll_and_footer_access(tmp_path):
    q, w = app_window(tmp_path)
    for size in ((1366, 697), (910, 441), (520, 420), (1280, 850), (520, 420)):
        w.resize(*size)
        pump(q)
        sizes = []
        for v in w.views:
            r = v.image_rect()
            assert r.width() == r.height()
            assert v.rect().contains(r)
            assert r.top() > 23 and r.bottom() < v.height()
            sizes.append(r.size())
        assert sizes[0] == sizes[1] == sizes[2]
        assert w.scroll.horizontalScrollBar().maximum() == 0
        assert w.centralWidget().rect().contains(w.details_button.mapTo(w.centralWidget(), w.details_button.rect().bottomRight()))
        if size[0] == 520:
            bar = w.scroll.verticalScrollBar()
            assert bar.maximum() > 0
            bar.setValue(bar.maximum())
            pump(q)
            visible = w.raw_group.mapTo(w.scroll.viewport(), w.raw_group.rect().center())
            # The lower content is reachable; top content scrolls away.
            assert w.prediction_group.mapTo(w.scroll.viewport(), w.prediction_group.rect().bottomRight()).y() <= w.scroll.viewport().height()
            bar.setValue(0)
    before = [v.size() for v in w.views]
    pump(q, .3)
    assert [v.size() for v in w.views] == before
    w.close()

def test_complete_stop_and_static_result_details(tmp_path):
    q, w = app_window(tmp_path)
    w.session = Session(tmp_path, w.device, w.feature, ROOT/"esp32_capture_921600.txt").start()
    assert w.session.done.wait(15)
    w.poll()
    assert w.status.text() == "Completed"
    assert not w.session.latest["stale"]
    assert w.session.meta["summary"]["completion_state"] == "Completed"
    assert len(w.session.history) == 18
    assert digest(w.session.path/"raw.stream") == digest(ROOT/"esp32_capture_921600.txt")
    assert w.window_label.text() == "Window 18 · Samples 8705–9728"
    before = json.dumps(w.detail_text(), sort_keys=True)
    pump(q, .15)
    w.poll()
    assert json.dumps(w.detail_text(), sort_keys=True) == before
    w.session.stop()
    assert w.session.state == "Completed"  # Stop after finalization cannot relabel history.
    w.session = Session(tmp_path, w.device, w.feature, ROOT/"esp32_capture_921600.txt", "replay").start()
    pump(q, .7)
    w.session.stop()
    assert w.session.done.wait(15)
    w.poll()
    assert w.status.text() == "Stopped"
    assert w.session.meta["summary"]["completion_state"] == "Stopped"
    counts = w.session.counts
    if counts.get("invalid", 0) == counts.get("stop_truncated_tail", 0):
        assert w.notice.isHidden()
    w.close()

def test_expected_stop_fragment_does_not_hide_other_qc_errors(tmp_path):
    q, w = app_window(tmp_path)
    w.session = Session(tmp_path, w.device, w.feature, ROOT/"esp32_capture_921600.txt")
    s = w.session.snapshot()
    s["counts"] = {"invalid": 1, "stop_truncated_tail": 1}
    assert w.operational_notice(s) == ""
    s["counts"]["invalid"] = 2
    assert "Invalid data detected" in w.operational_notice(s)
    s["counts"] = {"gap": 1}
    assert "Data gap detected" in w.operational_notice(s)
    # Finish the constructed session without leaving open file handles.
    w.session.start()
    assert w.session.done.wait(15)
    w.close()

def test_model_settings_optin_remains_explicit_and_locked(tmp_path):
    q, w = app_window(tmp_path)
    dialog = w.build_settings_dialog()
    assert not dialog.optin.isChecked() and not w.experimental_enabled
    dialog.optin.setChecked(True)
    assert w.experimental_enabled
    w.unload_model()
    assert not w.experimental_enabled
    dialog.deleteLater()
    w.session = Session(tmp_path, w.device, w.feature, ROOT/"esp32_capture_921600.txt", "replay").start()
    dialog = w.build_settings_dialog()
    assert not dialog.optin.isEnabled()
    w.set_experimental(True)
    assert not w.experimental_enabled
    w.session.stop()
    assert w.session.done.wait(10)
    dialog.close()
    w.close()

def test_successful_model_selection_resets_optin_without_running_model(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import app.inference
    q, w = app_window(tmp_path)
    descriptor = SimpleNamespace(features=dict(w.feature, window=2048, stride=1024), labels=["Normal", "B", "IR", "OR"],
        manifest={"architecture": "unit-test descriptor", "input_type": "gasf_cwt"}, snapshot={"unit_test_only": True}, fallback=None)
    monkeypatch.setattr(app.inference, "Inference", lambda path: descriptor)
    w.set_experimental(True)
    w.settings_dialog = w.build_settings_dialog()
    w.load_manifest("unit-test-only; no weights")
    assert not w.experimental_enabled
    assert not w.settings_dialog.model_page.isEnabled()
    deadline = time.perf_counter()+5
    while w.loading and time.perf_counter() < deadline:
        w.poll()
        pump(q, .02)
    assert w.model is descriptor
    assert not w.experimental_enabled and not w.settings_dialog.optin.isChecked()
    assert w.settings_dialog.model_page.isEnabled()
    assert w.settings_dialog.window_size.value() == 2048
    assert not w.settings_dialog.window_size.isEnabled()
    assert '"window": 2048' in w.settings_dialog.config_details.toPlainText()
    w.settings_dialog.optin.setChecked(True)
    assert w.experimental_enabled
    w.settings_dialog.close()
    w.settings_dialog = None
    w.unload_model()
    assert not w.experimental_enabled and w.model is None
    w.close()

def test_model_loaded_after_completed_preview_applies_to_next_session(tmp_path):
    from types import SimpleNamespace
    q, w = app_window(tmp_path)
    w.session = Session(tmp_path, w.device, w.feature, ROOT/"esp32_capture_921600.txt").start()
    assert w.session.done.wait(15)
    w.poll()
    w.model = SimpleNamespace(labels=["Normal", "B", "IR", "OR"], manifest={"architecture": "unit-test descriptor"})
    w.update_prediction()
    assert "Next session" in w.model_label.text()
    assert w.prediction.title.text() == "No prediction for this window"
    assert not w.prediction.bars
    assert w.displayed_packet["row"]["window_id"] == 18
    w.close()

def test_status_bytes_do_not_refresh_valid_sample_clock(tmp_path):
    from app.protocol import Sample
    d = load_json(ROOT/"configs/device/bd_binary_v2.json")
    f = load_json(ROOT/"configs/model/zip_preview.json")
    s = Session(tmp_path, d, f, "unit-test-only")
    try:
        s._consume([("sample", Sample(10, (.1, .2, .3), 1))])
        valid_at = s.last_data_at
        assert valid_at is not None
        s._consume([("status", {"protocol": 2, "kind": "status"})])
        assert s.last_data_at == valid_at
        s._consume([("sample", Sample(20, (.1, .2, .3), 2, flags=1))])
        assert s.last_data_at == valid_at
    finally:
        s.results.close()
        s.events.close()

def test_probability_bars_preserve_manifest_order_unit_fixture(tmp_path):
    q, w = app_window(tmp_path)
    # Presentation-only component test; this fixture is never saved as an app prediction.
    order = ["OR", "Normal", "IR", "B"]
    scores = dict(zip(order, [.1, .2, .3, .4]))
    row = {"prediction": {"class": "B", "probabilities": scores}}
    view = PredictionView()
    view.show_result(row, order, True, True)
    assert list(view.bars) == order
    assert [b.value() for b in view.bars.values()] == [100, 200, 300, 400]
    assert view.subtitle.text() == "Unvalidated · Model probabilities"
    view.close()
    w.close()

def test_qc_alerts_live_in_details_and_preserve_exact_window(tmp_path):
    q, w = app_window(tmp_path)
    w.session = Session(tmp_path, w.device, w.feature, ROOT/"esp32_capture_921600.txt").start()
    assert w.session.done.wait(15)
    w.poll()
    w.session.counts["gap"] += 1
    w.poll()
    assert "Data gap detected" in w.notice.text()
    assert not w.notice.isVisible()
    w.open_details()
    assert w.notice.isVisible()
    assert '"t0_us"' in w.details_text.toPlainText()
    assert '"segment"' in w.details_text.toPlainText()
    assert '"processing_ms"' in w.details_text.toPlainText()
    assert '"training_fs_hz"' in w.details_config.toPlainText()
    assert "result age" not in w.details_text.toPlainText().lower()
    w.details_dialog.close()
    w.close()
