from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import time
import pytest
from PySide6 import QtWidgets as W
from app.config import load_json, resource_root
from app.ui import MainWindow

ROOT = resource_root()
BINARY = ROOT/"configs/device/bd_binary_v2.json"
FEATURE = ROOT/"configs/model/zip_preview.json"


def window(root):
    q = W.QApplication.instance() or W.QApplication([])
    w = MainWindow(root)
    w.show()
    q.processEvents()
    return q, w


def test_apply_reopen_restart_and_axis_persist(tmp_path):
    q, w = window(tmp_path)
    w.axis.setCurrentIndex(1)
    w.mode.setCurrentText("Serial")
    w.port.setCurrentText("COM_UNIT_TEST")
    d = w.build_settings_dialog()
    d.device_path.setText(str(BINARY))
    d.feature_path.setText(str(FEATURE))
    assert w.device["protocol"] == "legacy_csv_v1"  # Browse/edit alone is a draft.
    assert "Draft" in d.apply_status.text()
    assert d.apply_draft()
    assert "Applied and saved" in d.apply_status.text()
    assert w.device["protocol"] == "bd_binary_v2" and w.device["axis"] == "y"
    assert not d.is_dirty()
    d.ask_draft_action = lambda: pytest.fail("Clean Close must not prompt")
    d.reject()
    again = w.build_settings_dialog()
    assert again.device_path.text() == str(BINARY.resolve())
    assert again.feature_path.text() == str(FEATURE.resolve())
    assert "bd_binary_v2" in again.applied_label.text()
    again.reject()
    w.close()
    q.processEvents()
    q2, restarted = window(tmp_path)
    assert restarted.device["protocol"] == "bd_binary_v2"
    assert restarted.axis.currentIndex() == 1
    assert restarted.port.currentText() == "COM_UNIT_TEST"
    assert restarted.mode.currentText() == "Serial"
    assert restarted.model is None and not restarted.experimental_enabled
    assert restarted.device_source["path"] == str(BINARY.resolve())
    restarted.close()


@pytest.mark.parametrize("action", ["apply", "discard", "cancel"])
def test_close_draft_choices(tmp_path, action):
    q, w = window(tmp_path)
    d = w.build_settings_dialog()
    d.show()
    q.processEvents()
    d.device_path.setText(str(BINARY))
    d.ask_draft_action = lambda: action
    d.reject()
    assert (w.device["protocol"] == "bd_binary_v2") == (action == "apply")
    if action == "cancel":
        assert d.isVisible() and d.is_dirty()
        d.ask_draft_action = lambda: "discard"
        d.reject()
    else:
        assert not d.isVisible()
    w.close()


def test_invalid_file_never_partially_applies_and_failed_apply_stays_open(tmp_path):
    q, w = window(tmp_path)
    before = deepcopy(w.preference_state())
    bad = tmp_path/"bad.json"
    bad.write_text('{"window": 1024}')
    d = w.build_settings_dialog()
    d.show()
    d.device_path.setText(str(BINARY))
    d.feature_path.setText(str(bad))
    assert not d.apply_draft()
    assert "Feature profile" in d.apply_status.text() and str(bad) in d.apply_status.text()
    assert w.preference_state() == before
    d.ask_draft_action = lambda: "apply"
    d.reject()
    assert d.isVisible() and d.is_dirty()
    d.ask_draft_action = lambda: "discard"
    d.reject()
    w.close()


def test_atomic_preferences_failure_preserves_applied_state(tmp_path, monkeypatch):
    q, w = window(tmp_path)
    w.persist_controls()
    before = w.preferences.path.read_bytes()
    original = Path.replace
    def failed_replace(self, target):
        if Path(target) == w.preferences.path:
            raise OSError("unit-test atomic replacement failure")
        return original(self, target)
    monkeypatch.setattr(Path, "replace", failed_replace)
    d = w.build_settings_dialog()
    d.device_path.setText(str(BINARY))
    assert not d.apply_draft()
    assert "replacement failure" in d.apply_status.text()
    assert w.device["protocol"] == "legacy_csv_v1"
    assert w.preferences.path.read_bytes() == before
    assert not list(w.preferences.path.parent.glob("*.tmp"))
    d.ask_draft_action = lambda: "discard"
    d.reject()
    # Do not trigger another write from close while the injected failure is active.
    monkeypatch.setattr(Path, "replace", original)
    w.close()


def test_missing_changed_corrupt_profile_or_preferences_visible(tmp_path):
    q, w = window(tmp_path)
    copied = tmp_path/"device.json"
    copied.write_bytes(BINARY.read_bytes())
    d = w.build_settings_dialog()
    d.device_path.setText(str(copied))
    assert d.apply_draft()
    d.reject()
    w.close()
    original_name = load_json(copied)["name"]
    changed = load_json(copied)
    changed["name"] = "Changed after Apply"
    copied.write_text(json.dumps(changed))
    q, changed_profile = window(tmp_path)
    assert changed_profile.device["name"] == original_name
    assert "profile changed" in changed_profile.preference_warnings[0]
    changed_profile.close()
    copied.write_text('{}')
    q, invalid_profile = window(tmp_path)
    assert invalid_profile.device["name"] == original_name
    assert "unavailable" in invalid_profile.preference_warnings[0]
    invalid_profile.close()
    copied.unlink()
    q, restored = window(tmp_path)
    assert restored.device["protocol"] == "bd_binary_v2"  # Last applied snapshot is explicit.
    assert restored.preference_warnings
    assert "attention" in restored.notice.text()
    assert "unavailable" in restored.build_settings_dialog().apply_status.text()
    restored.close()
    prefs = tmp_path/"settings/preferences.json"
    prefs.write_text('{"schema_version": 1, "device_source": []}')
    q, corrupt = window(tmp_path)
    assert corrupt.device["protocol"] == "legacy_csv_v1"
    assert "could not be restored" in corrupt.preference_warnings[0]
    corrupt.close()


def test_model_locked_feature_snapshot_no_model_or_optin_on_restart(tmp_path):
    q, w = window(tmp_path)
    cfg = dict(w.feature, window=2048, stride=1024)
    w.model = SimpleNamespace(features=cfg, manifest={"architecture": "unit-test descriptor"},
                              labels=["Normal", "B", "IR", "OR"], snapshot={"unit_test_only": True})
    w.feature = cfg
    w.feature_source = {"kind": "model", "name": "unit-test descriptor", "path": "", "sha256": None}
    w.experimental_enabled = True
    d = w.build_settings_dialog()
    assert not d.window_size.isEnabled() and d.window_size.value() == 2048
    d.feature_path.setText(str(tmp_path/"missing.json"))
    d.window_size.setValue(128)
    assert d.apply_draft()
    assert w.feature["window"] == 2048 and "Model-locked" in d.applied_label.text()
    saved = load_json(w.preferences.path)
    assert "model" not in saved and "experimental_enabled" not in saved
    saved.update(model="arbitrary-file.pth", experimental_enabled=True)
    w.preferences.path.write_text(json.dumps(saved))
    d.reject()
    # Closing would overwrite the injected extra keys; test restore before close.
    q, restored = window(tmp_path)
    assert restored.model is None and not restored.experimental_enabled
    assert restored.feature["window"] == 2048 and restored.feature_source["kind"] == "custom"
    restored.close()
    w.close()


def test_apply_button_visible_on_small_dialog(tmp_path):
    q, w = window(tmp_path)
    w.resize(520, 420)
    d = w.build_settings_dialog()
    d.show()
    q.processEvents()
    assert d.rect().contains(d.apply_button.mapTo(d, d.apply_button.rect().bottomRight()))
    assert d.rect().contains(d.close_button.mapTo(d, d.close_button.rect().bottomRight()))
    d.reject()
    w.close()
