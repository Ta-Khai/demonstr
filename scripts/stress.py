"""Ten-minute software-only replay with UI event-loop and memory observations."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import time
import numpy as np
import psutil
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=600)
    args = p.parse_args()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QTimer
    from app.config import resource_root, load_json
    from app.session import Session
    from app.ui import MainWindow
    torch.set_num_threads(2)
    root = resource_root()
    fixtures = root/"recordings/fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    fixture = fixtures/"repeated_unlabelled_capture.stream"
    data = (root/"esp32_capture_921600.txt").read_bytes()
    with fixture.open("wb") as out:
        for _ in range(int(args.seconds/4)+2):
            out.write(b"t_us,ax_g,ay_g,az_g\n")
            out.write(data)
    app = QApplication([])
    window = MainWindow(root)
    window.show()
    session = Session(root, window.device, window.feature, fixture, "replay").start()
    window.session = session
    began = previous = time.perf_counter()
    gaps, rss = deque(maxlen=10000), deque(maxlen=10000)
    max_queue = 0
    next_report = began
    def tick():
        nonlocal previous, max_queue, next_report
        now = time.perf_counter()
        gaps.append((now-previous)*1000)
        previous = now
        rss.append(psutil.Process().memory_info().rss/2**20)
        s = session.snapshot()
        max_queue = max(max_queue, s["queue_size"])
        if now-began >= args.seconds:
            session.stop()
        if now >= next_report:
            next_report = now+10
            (root/"docs/stress-running.json").write_text(json.dumps({"elapsed_s": now-began, "counts": s["counts"], "queue": s["queue_size"], "rss_mb": rss[-1]}))
        if session.done.is_set():
            window.grab().save(str(root/"docs/ui_replay.png"))
            report = {"scope": "Software-only paced replay; original unlabeled capture repeated with segment boundaries; no hardware, checkpoint or model evaluation", "requested_s": args.seconds,
                      "elapsed_s": now-began, "session": str(session.path.relative_to(root)), "max_observed_queue": max_queue,
                      "ui_timer_ms": {"p50": float(np.percentile(gaps, 50)), "p95": float(np.percentile(gaps, 95)), "max": max(gaps)},
                      "rss_mb": {"first": rss[0], "last": rss[-1], "peak": max(rss), "first_minute_median": float(np.median(list(rss)[:600])), "last_minute_median": float(np.median(list(rss)[-600:]))},
                      "summary": session.meta.get("summary"), "machine": session.meta["machine"]}
            (root/"docs/stress-report.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2))
            timer.stop()
            app.quit()
    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(100)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
