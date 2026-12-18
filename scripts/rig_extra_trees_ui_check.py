"""Offscreen same-window UI evidence; no hardware or inference opt-in change."""
import csv
import json
import os
from pathlib import Path
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtWidgets as W

from app.config import resource_root, load_json
from app.features import Features
from app.inference import Inference
from app.ui import MainWindow


def main():
    root = resource_root()
    model = Inference(root / "configs/model/rig_extra_trees_v1/manifest.json")
    sample = sorted((root / "build/rig_extra_trees_replay/app_Normal/recordings").glob("*/windows.jsonl"))[-1]
    session = sample.parent
    row = next(json.loads(s) for s in sample.read_text().splitlines() if json.loads(s)["status"] == "predicted")
    with (session / "signals.csv").open(newline="", encoding="utf-8") as stream:
        raw = np.asarray([float(s["selected_g"]) for s in csv.DictReader(stream)
                          if row["start_sample"] <= int(s["sample"]) <= row["end_sample"]], dtype=np.float32)
    assert len(raw) == model.features["window"]
    qt = W.QApplication.instance() or W.QApplication([])
    window = MainWindow(root / "build/rig_extra_trees_ui/data")
    window.model = model
    window.feature = model.features
    window.device = load_json(root / "configs/device/bd_binary_v2.json")
    window.experimental_enabled = True
    packet = {"row": row, "raw": raw, "tensor": Features(model.features)(raw)}
    window.show_packet(packet)
    output = root / "build/rig_extra_trees_ui"
    output.mkdir(parents=True, exist_ok=True)
    checks = []
    window.show()
    for width, height in ((1366, 697), (910, 441), (520, 420)):
        window.resize(width, height)
        qt.processEvents(); qt.processEvents()
        assert window.scroll.horizontalScrollBar().maximum() == 0
        assert list(window.prediction.bars) == model.labels
        assert window.prediction.unsupported.isVisible()
        assert window.displayed_packet["row"]["window_id"] == row["window_id"]
        window.grab().save(str(output / f"rig_{width}.png"))
        checks.append({"size": [width,height], "vertical_scroll": window.scroll.verticalScrollBar().maximum(),
                       "horizontal_scroll": window.scroll.horizontalScrollBar().maximum()})
    result = {"window_id": row["window_id"], "source_bounds": [row["start_sample"], row["end_sample"]],
              "prediction": row["prediction"]["class"], "bars": list(window.prediction.bars),
              "B_supported": False, "B_text": window.prediction.unsupported.text(), "checks": checks, "scope": "Qt offscreen rendering on developer machine; no physical DPI or native input test"}
    (root / "docs/rig_extra_trees_ui.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    window.close()


if __name__ == "__main__":
    main()
