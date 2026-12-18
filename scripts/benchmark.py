import json
from pathlib import Path
from app.config import load_json, resource_root
from app.session import Session
import torch


def main():
    root = resource_root()
    torch.set_num_threads(2)
    session = Session(root, load_json(root/"configs/device/legacy_adxl345.json"), load_json(root/"configs/model/zip_preview.json"), root/"esp32_capture_921600.txt").start()
    session.done.wait()
    report = {"scope": "Offline original unlabeled recording; no serial device or model", "session": str(session.path.relative_to(root)), "machine": session.meta["machine"], "summary": session.meta["summary"]}
    (root/"docs/benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 1 if session.error else 0


if __name__ == "__main__":
    raise SystemExit(main())
