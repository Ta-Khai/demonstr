from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
import sys
import time
import torch
from .config import default_data_root, load_json, resource_root


def main():
    p = argparse.ArgumentParser(description="Bearing Diagnostics — capture, replay and offline features")
    p.add_argument("--analyze", type=Path)
    p.add_argument("--mode", choices=["offline", "replay", "serial"], default="offline")
    p.add_argument("--port")
    p.add_argument("--device", type=Path)
    p.add_argument("--features", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--experimental", action="store_true")
    p.add_argument("--data-root", type=Path, default=default_data_root())
    p.add_argument("--seconds", type=float)
    p.add_argument("--screenshot", type=Path, help="Offscreen UI smoke artifact")
    p.add_argument("--settings-smoke", choices=["apply", "restore"], help=argparse.SUPPRESS)
    p.add_argument("--integration-smoke",type=Path,help=argparse.SUPPRESS)
    p.add_argument("--signal-profile",type=Path,help="Explicit saved signal snapshot; no baseline is invented")
    args = p.parse_args()
    torch.set_num_threads(2)
    args.data_root.mkdir(parents=True, exist_ok=True)
    (args.data_root/"logs").mkdir(exist_ok=True)
    logging.basicConfig(filename=args.data_root/"logs/app.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(threadName)s %(message)s")
    if args.analyze or args.port:
        from .session import Session
        model = None
        if args.manifest:
            from .inference import Inference
            model = Inference(args.manifest)
        device = load_json(args.device or resource_root()/"configs/device/legacy_adxl345.json")
        feature = model.features if model else load_json(args.features or resource_root()/"configs/model/proposed_gasf_cwt.json")
        source = args.port if args.mode == "serial" else args.analyze
        if not source:
            p.error("Provide --port for serial or --analyze for file input")
        signal_profile=load_json(args.signal_profile) if args.signal_profile else None
        if signal_profile is None and args.mode!="serial" and source and (Path(source).parent/"session.json").exists():
            signal_profile=load_json(Path(source).parent/"session.json").get("signal_profile")
        session = Session(args.data_root, device, feature, source, args.mode, model, args.experimental,signal_profile=signal_profile).start()
        try:
            while not session.done.wait(0.1):
                if args.seconds and time.perf_counter()-session.started >= args.seconds:
                    session.stop()
        except KeyboardInterrupt:
            session.stop()
            session.done.wait()
        print(json.dumps({"session": str(session.path), "summary": session.meta.get("summary"), "error": session.error}, indent=2))
        return 1 if session.error else 0
    if args.screenshot or args.settings_smoke or args.integration_smoke:
        import os
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QTimer
    from .ui import MainWindow
    qt = QApplication(sys.argv[:1])
    window = MainWindow(args.data_root)
    window.show()
    if args.integration_smoke:
        from .integration_diagnostics import capture_ui
        capture_ui(qt,window,args.integration_smoke)
        window.close()
        return 0
    if args.settings_smoke:
        from .settings_diagnostics import check_settings
        return check_settings(qt, window, args.data_root, args.settings_smoke)
    if args.screenshot:
        def grab():
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            window.grab().save(str(args.screenshot))
            qt.quit()
        QTimer.singleShot(1200, grab)
    return qt.exec()


if __name__ == "__main__":
    raise SystemExit(main())
