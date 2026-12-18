"""Read-only audit of the user's session; replay copies and UI checks under workspace."""
import argparse
import json
import os
from pathlib import Path
import time
import uuid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scale", type=float, default=1.25)
    p.add_argument("--original-session", type=Path, required=True)
    args = p.parse_args()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_SCALE_FACTOR"] = str(args.scale)
    import torch
    from PySide6 import QtCore, QtWidgets as W
    from app import __version__
    from app.config import digest, load_json, resource_root
    from app.session import Session
    from app.ui import MainWindow
    root = resource_root()
    original = args.original_session
    copied = root/"inputs/serial_followup/20261207T075927Z_188ed6e0"
    names = ("raw.stream", "session.json", "events.jsonl", "windows.jsonl")
    before = {n: digest(original/n) for n in names}
    assert all(digest(copied/n) == h for n, h in before.items())
    source = load_json(copied/"session.json")
    assert source["device"]["protocol"] == "bd_binary_v2"
    assert source["device"]["baud"] == 921600 and source["device"]["raw_to_g"] == .0039
    assert source["model"] is None and not source["experimental_enabled"]
    torch.set_num_threads(2)
    q = W.QApplication([])
    out = root/"docs/settings_followup"/f"scale_{round(args.scale*100)}"
    out.mkdir(parents=True, exist_ok=True)
    data = root/"build/settings_followup"/f"scale_{round(args.scale*100)}"/uuid.uuid4().hex[:8]
    w = MainWindow(data)
    w.resize(910, 441)
    w.show()
    def pump(seconds=.15):
        until = time.perf_counter()+seconds
        while time.perf_counter() < until:
            q.processEvents()
            time.sleep(.005)
    def shot(name, widget):
        pump()
        widget.grab().save(str(out/f"{name}.png"))
    w.mode.setCurrentText("Offline analysis")
    w.set_source(copied/"raw.stream")
    d = w.build_settings_dialog()
    d.show()
    d.device_path.setText(str(root/"configs/device/bd_binary_v2.json"))
    d.feature_path.setText(str(root/"configs/model/zip_preview.json"))
    shot("draft", d)
    assert d.is_dirty()
    assert d.apply_draft()
    assert not w.experimental_enabled and w.model is None
    shot("applied_saved", d)
    assert d.rect().contains(d.apply_button.mapTo(d, d.apply_button.rect().bottomRight()))
    d.reject()
    d = w.build_settings_dialog()
    d.show()
    assert d.device_path.text().endswith("bd_binary_v2.json")
    shot("reopened", d)
    d.device_path.setText(str(data/"missing.json"))
    assert not d.apply_draft()
    shot("invalid_draft", d)
    assert w.device["protocol"] == "bd_binary_v2"
    d.ask_draft_action = lambda: "discard"
    d.reject()
    w.close()
    pump()
    w = MainWindow(data)
    w.resize(910, 441)
    w.show()
    w.set_source(copied/"raw.stream")
    assert w.device["protocol"] == "bd_binary_v2" and not w.experimental_enabled and w.model is None
    d = w.build_settings_dialog()
    d.show()
    shot("restart_restored", d)
    d.reject()
    s = Session(data, source["device"], source["feature_config"], copied/"raw.stream", "offline",
                specimen={"true_label": "unknown", "evaluation_split": "development", "notes": "Replay of copied saved session with explicit Stop at final read; no physical port opened"})
    consume_original = s._consume
    def consume(events):
        consume_original(events)
        if s.counts["sample"] == source["summary"]["counts"]["sample"]:
            s.stop()
    s._consume = consume
    w.session = s.start()
    until = time.perf_counter()+30
    while not s.done.is_set() and time.perf_counter() < until:
        pump(.05)
    assert s.done.is_set() and not s.error
    w.poll()
    assert s.counts["features_only"] == 21
    assert s.counts["invalid"] == 2 and s.counts["device_error_flags"] == 7
    assert s.counts["startup_framing_recovery"] == 1 and s.counts["startup_flag_frames"] == 7
    assert s.counts["stop_truncated_tail"] == 1
    assert "recovered" in w.notice.text() and "Invalid data detected" not in w.notice.text()
    assert digest(s.path/"raw.stream") == source["raw_sha256"]
    shot("saved_serial_replay", w)
    w.open_details()
    shot("qc_details", w.details_dialog)
    w.details_dialog.hide()
    after = {n: digest(original/n) for n in names}
    assert before == after
    report = {"app_version": __version__, "scope": "Saved real serial evidence read-only; copy replay/UI simulation, no new serial port opened, no flashing",
              "scale_simulation": args.scale, "source_hashes_before": before, "source_hashes_after": after,
              "applied_original_profile": source["device"], "original_model": source["model"], "original_optin": source["experimental_enabled"],
              "original_summary": source["summary"], "replay_session": str(s.path.relative_to(root)), "replay_summary": s.meta["summary"],
              "stop_tail": s.meta["decoder_final_tail"], "main_notice": w.notice.text(),
              "preferences_path": str(w.preferences.path.relative_to(root)),
              "preferences_restore": "Binary v2 restored; model None; opt-in false",
              "application_source_sha256": {str(f.relative_to(root)): digest(f) for f in (root/"app").glob("*.py")}}
    (out/"report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"scale": args.scale, "passed": True, "windows": s.counts["features_only"], "notice": w.notice.text()}))
    w.close()


if __name__ == "__main__":
    main()
