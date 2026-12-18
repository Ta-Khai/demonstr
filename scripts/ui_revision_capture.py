"""Capture actual app states; offscreen cases explicitly simulate screen/DPI budgets."""
import argparse
import json
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--screen", default="1366x768")
    parser.add_argument("--scale", type=float, default=1.)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    sw, sh = map(int, args.screen.split("x"))
    if not args.native:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        os.environ["QT_SCALE_FACTOR"] = str(args.scale)
    else:
        os.environ.pop("QT_QPA_PLATFORM", None)
        os.environ.pop("QT_SCALE_FACTOR", None)
    import torch
    from PySide6 import QtCore, QtWidgets as W
    from app.config import resource_root, digest
    from app import __version__
    from app.ui import MainWindow
    torch.set_num_threads(2)
    root = resource_root()
    qt = W.QApplication([])
    screen = qt.primaryScreen()
    scale = screen.devicePixelRatio() if args.native else args.scale
    name = "native_current" if args.native else f"{sw}x{sh}_{round(scale*100)}"
    folder = root/"docs/ui_revision"/name
    folder.mkdir(parents=True, exist_ok=True)
    w = MainWindow(root/"build/ui_revision"/name)
    if args.native:
        w.showMaximized()
    else:
        # Explicit logical allowances: 40 taskbar + 31 title bar; maximized frame.
        # These are simulation assumptions, not observed Windows chrome sizes.
        w.resize(int(sw/scale), int(sh/scale)-71)
        w.show()
    def pump(seconds=.12):
        until = time.perf_counter()+seconds
        while time.perf_counter() < until:
            qt.processEvents()
            time.sleep(.005)
    checks = []
    def capture(label, widget=None):
        pump()
        (widget or w).grab().save(str(folder/f"{label}.png"))
        squares = []
        for view in w.views:
            r = view.image_rect()
            assert r.width() == r.height() and view.rect().contains(r)
            squares.append([r.width(), r.height()])
        assert squares[0] == squares[1] == squares[2]
        assert w.scroll.horizontalScrollBar().maximum() == 0
        assert w.centralWidget().rect().contains(w.details_button.mapTo(w.centralWidget(), w.details_button.rect().bottomRight()))
        checks.append({"state": label, "status": w.status.text(), "window_label": w.window_label.text(),
                       "squares_logical_px": squares, "vertical_scroll_max": w.scroll.verticalScrollBar().maximum(),
                       "vertical_scroll_value": w.scroll.verticalScrollBar().value(), "horizontal_scroll_max": 0})
    pump()
    capture("ready")
    original = root/"esp32_capture_921600.txt"
    w.set_source(original)
    w.specimen_dialog = lambda: {"true_label": "unknown", "evaluation_split": "development", "notes": "UI verification using original unlabeled capture; no rig or checkpoint"}
    w.start_stop()
    until = time.perf_counter()+12
    while not w.displayed_packet and time.perf_counter() < until:
        pump(.05)
        w.poll()
    assert w.displayed_packet is not None and not w.session.done.is_set()
    capture("replay_active")
    w.raw_mode.setCurrentText("Live")
    capture("replay_live")
    w.raw_mode.setCurrentText("Window")
    while not w.session.done.is_set():
        pump(.05)
    w.poll()
    assert w.status.text() == "Completed"
    assert len(w.session.history) == 18
    assert digest(w.session.path/"raw.stream") == digest(original)
    assert w.displayed_packet["row"]["start_sample"] == 8705
    capture("completed")
    completed_session = str(w.session.path.relative_to(root))
    w.tabs.setCurrentIndex(1)
    capture("history_tab")
    w.table.selectRow(0)
    w.select_window(0, 0)
    while w.window_loading:
        pump(.05)
        w.poll()
    assert w.displayed_packet["row"]["window_id"] == 1
    assert w.raw_mode.currentText() == "Window"
    capture("history_window")
    w.open_details()
    capture("details", w.details_dialog)
    w.details_dialog.hide()
    settings = w.build_settings_dialog()
    settings.show()
    capture("settings", settings)
    settings.findChild(W.QTabWidget).setCurrentIndex(1)
    capture("model_settings", settings)
    settings.findChild(W.QTabWidget).setCurrentIndex(2)
    capture("configuration_details", settings)
    settings.close()
    w.follow.setChecked(True)
    w.start_stop()
    pump(1.)
    w.poll()
    w.start_stop()
    while not w.session.done.is_set():
        pump(.05)
    w.poll()
    assert w.status.text() == "Stopped"
    capture("stopped")
    stopped_session = str(w.session.path.relative_to(root))
    frozen = json.dumps(w.detail_text(), sort_keys=True)
    pump(.3)
    w.poll()
    assert json.dumps(w.detail_text(), sort_keys=True) == frozen
    size = w.size()
    if args.native:
        w.showNormal()
    w.resize(520, 420)
    pump()
    capture("small_top")
    bar = w.scroll.verticalScrollBar()
    assert bar.maximum() > 0
    bar.setValue(bar.maximum())
    pump()
    capture("small_bottom")
    assert w.prediction_group.mapTo(w.scroll.viewport(), w.prediction_group.rect().bottomRight()).y() <= w.scroll.viewport().height()
    report = {"scope": "Actual app widgets using real unlabeled replay; no synthetic predictions, checkpoint or rig",
              "app_version": __version__, "application_source_sha256": {p: digest(root/p) for p in ("app/ui.py", "app/session.py")},
              "display_test": "Observed current Windows Qt platform/DPI" if args.native else "Qt offscreen scale simulation; not physical Windows display testing",
              "requested_physical_screen_px": [sw, sh] if not args.native else None,
              "scale": scale, "client_logical_px": [size.width(), size.height()],
              "chrome_allowance_logical_px": {"taskbar": 40, "titlebar": 31, "maximized_frame": 0} if not args.native else "Actual showMaximized / QScreen availableGeometry; see geometry below",
              "qt_screen_geometry": [screen.geometry().width(), screen.geometry().height()],
              "qt_available_geometry": [screen.availableGeometry().width(), screen.availableGeometry().height()],
              "qt_logical_dpi": screen.logicalDotsPerInch(), "device_pixel_ratio": w.devicePixelRatioF(),
              "completed_session": completed_session, "stopped_session": stopped_session,
              "source_sha256": digest(original), "completed_window_count": 18,
              "static_terminal_details": True, "checks": checks}
    (folder/"report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"case": name, "client": report["client_logical_px"], "checks": len(checks), "passed": True}))
    w.close()


if __name__ == "__main__":
    main()
