"""Render a real offline feature session in the actual UI for visual inspection."""
import os
import time
import torch


def main():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from app.config import resource_root
    from app.ui import MainWindow
    from app.session import Session
    root = resource_root()
    torch.set_num_threads(2)
    qt = QApplication([])
    window = MainWindow(root)
    window.show()
    window.session = Session(root, window.device, window.feature, root/"esp32_capture_921600.txt").start()
    while not window.session.done.is_set():
        qt.processEvents()
        time.sleep(.01)
    window.poll()
    qt.processEvents()
    window.grab().save(str(root/"docs/ui_features.png"))
    window.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
