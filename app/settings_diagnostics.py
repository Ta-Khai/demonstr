"""Explicit offscreen packaged-UI diagnostic; never opens a recording/serial port."""
import json
from .config import resource_root


def check_settings(qt, window, data_root, stage):
    from . import __version__
    data_root = data_root.resolve()
    # A caller must provide an isolated test folder. Do not overwrite real preferences.
    if data_root.name != "settings-smoke-isolated":
        raise ValueError("Settings diagnostic requires an isolated settings-smoke-isolated folder")
    root = resource_root()
    device_path = str(root/"configs/device/bd_binary_v2.json")
    feature_path = str(root/"configs/model/zip_preview.json")
    dialog = window.build_settings_dialog()
    dialog.show()
    qt.processEvents()
    if stage == "apply":
        dialog.device_path.setText(device_path)
        dialog.feature_path.setText(feature_path)
        assert dialog.is_dirty()
        assert "Draft" in dialog.apply_status.text()
        assert dialog.apply_draft()
        assert "Applied and saved" in dialog.apply_status.text()
        qt.processEvents()
        dialog.grab().save(str(data_root/"apply.png"))
        dialog.reject()
        dialog = window.build_settings_dialog()
        dialog.show()
        qt.processEvents()
        assert dialog.device_path.text() == device_path
        assert dialog.feature_path.text() == feature_path
        dialog.grab().save(str(data_root/"reopened.png"))
        dialog.device_path.setText(str(data_root/"missing.json"))
        assert not dialog.apply_draft()
        assert "Cannot apply" in dialog.apply_status.text()
        assert window.device["protocol"] == "bd_binary_v2"
        dialog.ask_draft_action = lambda: "discard"
    else:
        assert dialog.device_path.text() == device_path
        assert dialog.feature_path.text() == feature_path
        dialog.grab().save(str(data_root/"restart_restored.png"))
    assert window.device["protocol"] == "bd_binary_v2"
    assert window.model is None and not window.experimental_enabled
    assert dialog.rect().contains(dialog.apply_button.mapTo(dialog, dialog.apply_button.rect().bottomRight()))
    report = {"app_version": __version__, "stage": stage, "passed": True,
              "scope": "Packaged Qt offscreen diagnostic; no Windows input injection or physical serial",
              "device_path": device_path, "feature_path": feature_path,
              "protocol": window.device["protocol"], "model": None, "experimental_enabled": False}
    (data_root/f"{stage}.json").write_text(json.dumps(report, indent=2))
    dialog.reject()
    window.close()
    qt.processEvents()
    return 0
