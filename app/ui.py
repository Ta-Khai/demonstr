from __future__ import annotations
import json
import logging
import os
from pathlib import Path
import queue
import threading
import time
import zipfile
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets as W
from serial.tools import list_ports
from .config import default_data_root, load_json, resource_root, validate_device, validate_feature, digest
from .features import Features
from .session import Session
from .preferences import Preferences, profile_source
from copy import deepcopy
import tempfile

STYLE = """
QWidget {color:#e1e8ec;font-family:'Segoe UI';font-size:13px;}
QMainWindow,QDialog,QScrollArea,QWidget#surface {background:#171f24;}
QGroupBox {background:#222e34;border:1px solid #40525c;border-radius:5px;margin-top:10px;padding:14px 10px 10px;}
QGroupBox::title {subcontrol-origin:margin;left:12px;padding:0 5px;color:#c7d7df;}
QPushButton,QComboBox,QSpinBox,QLineEdit {background:#2c3b44;border:1px solid #546b77;padding:6px 10px;border-radius:4px;}
QPushButton:hover {background:#3e5562;} QPushButton:disabled {color:#687d88;border-color:#35464e;}
QPushButton#primary {background:#bdd4d9;color:#14282e;font-weight:bold;padding:7px 24px;}
QTableWidget,QPlainTextEdit {background:#1e2a31;border:1px solid #40525c;gridline-color:#35464f;}
QHeaderView::section {background:#2e404b;padding:6px;border:0;}
QLabel#muted {color:#9fb4bf;} QLabel#notice {color:#e6c482;padding:5px;}
QTabWidget::pane {border:0;} QTabBar::tab {background:#222e34;padding:8px 18px;margin-right:3px;}
QTabBar::tab:selected {background:#354b57;} QCheckBox {spacing:7px;}
QToolTip {background:#30434f;color:white;}
QProgressBar {background:#18252c;border:1px solid #40525c;border-radius:3px;text-align:center;min-height:16px;}
QProgressBar::chunk {background:#4d828c;}
QScrollBar:vertical {background:#222e34;width:14px;} QScrollBar::handle:vertical {background:#607b88;min-height:24px;}
"""

class FlowLayout(W.QLayout):
    """Wrap compact toolbar groups at narrow logical widths."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.items = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(8)

    def addItem(self, item):
        self.items.append(item)

    def count(self):
        return len(self.items)

    def itemAt(self, i):
        return self.items[i] if 0 <= i < len(self.items) else None

    def takeAt(self, i):
        return self.items.pop(i) if 0 <= i < len(self.items) else None

    def expandingDirections(self):
        return QtCore.Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self.arrange(QtCore.QRect(0, 0, width, 0), True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self.arrange(rect, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        sizes = [i.minimumSize() for i in self.items if not i.isEmpty()]
        return QtCore.QSize(max((s.width() for s in sizes), default=0), max((s.height() for s in sizes), default=0))

    def arrange(self, rect, measure):
        x, y, row_h = rect.x(), rect.y(), 0
        for item in self.items:
            if item.isEmpty():
                continue
            size = item.sizeHint()
            width = min(size.width(), rect.width())
            if x > rect.x() and x + width > rect.right() + 1:
                x, y, row_h = rect.x(), y + row_h + self.spacing(), 0
            if not measure:
                item.setGeometry(QtCore.QRect(x, y, width, size.height()))
            x += width + self.spacing()
            row_h = max(row_h, size.height())
        return y + row_h - rect.y()

class ElidedLabel(W.QLabel):
    def __init__(self, text=""):
        super().__init__()
        self.full_text = text
        self.setMinimumWidth(50)
        self.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
        self.setToolTip(text)

    def setText(self, text):
        self.full_text = text
        self.setToolTip(text)
        self.update()

    def text(self):
        return self.full_text

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        text = self.fontMetrics().elidedText(self.full_text, QtCore.Qt.TextElideMode.ElideMiddle, max(0, self.width()-2))
        p.drawText(self.rect(), QtCore.Qt.AlignmentFlag.AlignVCenter, text)

class Plot(W.QWidget):
    def __init__(self):
        super().__init__()
        self.xy, self.fixed = [], False
        self.setMinimumHeight(145)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("#222e34"))
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        area = QtCore.QRectF(54, 18, max(1, self.width()-70), max(1, self.height()-64))
        p.setPen(QtGui.QColor("#354b57"))
        for i in range(5):
            x, y = area.left()+area.width()*i/4, area.top()+area.height()*i/4
            p.drawLine(QtCore.QPointF(x, area.top()), QtCore.QPointF(x, area.bottom()))
            p.drawLine(QtCore.QPointF(area.left(), y), QtCore.QPointF(area.right(), y))
        if len(self.xy) > 1:
            a = np.asarray(self.xy)
            right = a[-1, 0]
            left = right-2 if self.fixed else a[0, 0]
            a = a[a[:, 0] >= left]
            lo, hi = float(a[:, 1].min()), float(a[:, 1].max())
            pad = max((hi-lo)*0.1, .01)
            lo, hi = lo-pad, hi+pad
            buckets = np.array_split(a, min(len(a), max(1, int(area.width()))))
            p.setPen(QtGui.QPen(QtGui.QColor("#92d1db"), 1))
            trace = QtGui.QPainterPath()
            for i, chunk in enumerate(buckets):
                x = area.left()+(chunk[-1, 0]-left)/max(right-left, 1e-9)*area.width()
                ys = area.bottom()-(chunk[:, 1]-lo)/(hi-lo)*area.height()
                p.drawLine(QtCore.QPointF(x, ys.min()), QtCore.QPointF(x, ys.max()+1))
                if i == 0:
                    trace.moveTo(x, ys[-1])
                else:
                    trace.lineTo(x, ys[-1])
            p.drawPath(trace)
            p.setPen(QtGui.QColor("#9fb4bf"))
            p.drawText(2, int(area.top()+12), f"{hi:.2f}")
            p.drawText(2, int(area.bottom()), f"{lo:.2f}")
            p.drawText(int(area.left()), self.height()-28, f"{left:.3f}" if self.fixed else f"{left:.0f}")
            label = f"{right:.3f}" if self.fixed else f"{right:.0f}"
            p.drawText(int(area.right()-self.fontMetrics().horizontalAdvance(label)), self.height()-28, label)
        p.setPen(QtGui.QColor("#9fb4bf"))
        p.drawText(3, 12, "g")
        p.drawText(self.rect().adjusted(0, 0, 0, -5), QtCore.Qt.AlignmentFlag.AlignBottom | QtCore.Qt.AlignmentFlag.AlignHCenter,
                   "Device time (s) · 2 s viewport" if self.fixed else "Sample index")

class FeatureView(W.QWidget):
    """One square for empty/data states; no pixmap or text size-hint feedback."""
    def __init__(self, name):
        super().__init__()
        self.name, self.rgb, self.qimage = name, None, None
        self.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Fixed)

    def image_rect(self):
        side = max(1, min(self.width()-24, self.height()-48))
        return QtCore.QRect((self.width()-side)//2, 36, side, side)

    def clear(self):
        self.rgb = self.qimage = None
        self.update()

    def set_array(self, a):
        v = np.clip((a+1)/2, 0, 1)
        stops = np.array([[15, 28, 55], [28, 105, 142], [65, 185, 181], [242, 221, 151]], float)
        if self.name == "GADF":
            stops = np.array([[41, 83, 127], [157, 184, 188], [238, 218, 166], [164, 99, 56]], float)
        pos = np.linspace(0, 1, len(stops))
        self.rgb = np.stack([np.interp(v, pos, stops[:, i]) for i in range(3)], -1).astype(np.uint8)
        h, w, _ = self.rgb.shape
        self.qimage = QtGui.QImage(self.rgb.data, w, h, w*3, QtGui.QImage.Format.Format_RGB888).copy()
        self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QtGui.QColor("#222e34"))
        p.setPen(QtGui.QColor("#40525c"))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        p.setPen(QtGui.QColor("#d7e9ed"))
        font = p.font()
        font.setBold(True)
        p.setFont(font)
        p.drawText(13, 23, self.name)
        square = self.image_rect()
        if self.qimage is not None:
            p.drawImage(square, self.qimage)
        else:
            p.fillRect(square, QtGui.QColor("#1b272e"))
            p.setPen(QtGui.QColor("#9fb4bf"))
            font.setBold(False)
            p.setFont(font)
            p.drawText(square, QtCore.Qt.AlignmentFlag.AlignCenter, "Waiting for data")
        p.setPen(QtGui.QColor("#49606b"))
        p.drawRect(square.adjusted(0, 0, -1, -1))

class FeatureGrid(W.QWidget):
    def __init__(self):
        super().__init__()
        self.grid = W.QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(12)
        self.views = [FeatureView(n) for n in ("GASF", "GADF", "CWT")]
        self.columns = 0
        self.viewport_height = 10000
        self.reflow(900)

    def reflow(self, width):
        cols = 3 if width >= 620 else 1
        side = max(160, min(440, (max(1, width)-(cols-1)*12)//cols-24))
        if cols == 3:
            side = min(side, max(160, self.viewport_height-60))
        if cols != self.columns:
            for v in self.views:
                self.grid.removeWidget(v)
            for i, v in enumerate(self.views):
                self.grid.addWidget(v, i//cols, i%cols)
            for i in range(3):
                self.grid.setColumnStretch(i, 1 if i < cols else 0)
            self.columns = cols
        for v in self.views:
            v.setFixedHeight(side+48)
        height = (3//cols)*(side+48)+(3//cols-1)*12
        self.setMinimumHeight(height)
        self.setMaximumHeight(height)

    def resizeEvent(self, event):
        self.reflow(event.size().width())
        super().resizeEvent(event)

class PredictionView(W.QWidget):
    def __init__(self):
        super().__init__()
        col = W.QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        self.title = W.QLabel("No model loaded")
        self.title.setStyleSheet("font-size:20px;font-weight:600;")
        self.title.setWordWrap(True)
        self.subtitle = W.QLabel("Load a model to enable prediction.")
        self.subtitle.setWordWrap(True)
        self.subtitle.setObjectName("muted")
        col.addWidget(self.title)
        col.addWidget(self.subtitle)
        self.unsupported = W.QLabel("B: N/A (not supported by this model)")
        self.unsupported.setObjectName("muted")
        self.unsupported.hide()
        col.addWidget(self.unsupported)
        self.bar_host = W.QWidget()
        self.bar_layout = W.QFormLayout(self.bar_host)
        self.bar_layout.setContentsMargins(0, 6, 0, 0)
        self.bars = {}
        col.addWidget(self.bar_host)
        col.addStretch()

    def show_result(self, row, order, loaded, experimental):
        self.unsupported.setVisible(loaded and len(order)==3 and set(order)=={"IR","Normal","OR"})
        pred = row.get("prediction") if row else None
        if pred:
            self.title.setText(pred["class"])
            self.subtitle.setText(pred.get("validation", "Unvalidated") + " · Model probabilities")
            scores = pred["probabilities"]
            if list(self.bars) != list(order):
                while self.bar_layout.rowCount():
                    self.bar_layout.removeRow(0)
                self.bars = {}
                for label in order:
                    bar = W.QProgressBar()
                    bar.setRange(0, 1000)
                    self.bars[label] = bar
                    self.bar_layout.addRow(label, bar)
            for label, bar in self.bars.items():
                score = float(scores[label])
                bar.setValue(round(score*1000))
                bar.setFormat(f"{score:.3f}")
            self.bar_host.show()
        else:
            self.bar_host.hide()
            if not loaded:
                self.title.setText("No model loaded")
                self.subtitle.setText("Load a model to enable prediction.")
            elif not experimental:
                self.title.setText("Prediction disabled")
                self.subtitle.setText("Enable experimental inference in Settings.")
            elif row and row["status"] == "invalid_window":
                self.title.setText("Invalid window")
                self.subtitle.setText("Prediction blocked · See Details.")
            else:
                self.title.setText("Waiting for data")
                self.subtitle.setText("Unvalidated")

class MainWindow(W.QMainWindow):
    def __init__(self, data_root=None):
        super().__init__()
        if "Segoe UI" not in QtGui.QFontDatabase.families():
            font = Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts/segoeui.ttf"
            if font.is_file():
                QtGui.QFontDatabase.addApplicationFont(str(font))
        self.setWindowTitle("Bearing Diagnostics")
        self.resize(1280, 850)
        self.setMinimumSize(360, 320)
        self.root = Path(data_root or default_data_root())
        self.preferences = Preferences(self.root/"settings/preferences.json")
        self.device = load_json(resource_root()/"configs/device/legacy_adxl345.json")
        self.feature = load_json(resource_root()/"configs/model/proposed_gasf_cwt.json")
        self.device_source = profile_source("built_in", self.device["name"])
        self.feature_source = profile_source("built_in", "Proposed GASF+CWT preview (checkpoint unconfirmed)")
        restored, self.preference_warnings = self.preferences.restore()
        self.restored_mode = "Replay"
        if restored:
            self.device, self.feature = restored["device"], restored["feature"]
            self.device_source, self.feature_source = restored["device_source"], restored["feature_source"]
            self.root, self.restored_mode = Path(restored["data_root"]), restored["mode"]
        self.preferences_ready = False
        self.model = self.session = None
        self.signal_profile = None
        self.mailbox = queue.Queue()
        self.last_packet = self.displayed_packet = None
        self.loading = self.window_loading = False
        self.experimental_enabled = False
        self.selection_generation = 0
        self.details_dialog = self.settings_dialog = None
        self.source_path = ""
        self.last_snapshot = None
        self.last_model_error = None
        self.setStyleSheet(STYLE)
        body = W.QWidget()
        body.setObjectName("surface")
        self.setCentralWidget(body)
        outer = W.QVBoxLayout(body)
        outer.setContentsMargins(16, 10, 16, 10)
        outer.setSpacing(8)
        title = W.QLabel("B  |  Bearing Diagnostics")
        title.setStyleSheet("font-size:20px;font-weight:600;")
        outer.addWidget(title)
        toolbar = W.QWidget()
        self.flow = FlowLayout(toolbar)
        self.mode = W.QComboBox()
        self.mode.addItems(["Replay", "Offline analysis", "Serial"])
        self.flow.addWidget(self.control_group("Mode", self.mode))
        self.source_stack = W.QStackedWidget()
        self.source_stack.setFixedWidth(320)
        self.file = ElidedLabel()
        self.browse = W.QPushButton("Open recording")
        self.browse.clicked.connect(self.choose_file)
        file_group = W.QWidget()
        file_layout = W.QHBoxLayout(file_group)
        file_layout.setContentsMargins(0, 0, 0, 0)
        file_layout.addWidget(self.file, 1)
        file_layout.addWidget(self.browse)
        self.source_stack.addWidget(file_group)
        serial_group = W.QWidget()
        serial_layout = W.QHBoxLayout(serial_group)
        serial_layout.setContentsMargins(0, 0, 0, 0)
        self.port = W.QComboBox()
        self.port.setEditable(True)
        self.refresh = W.QPushButton("Refresh ports")
        self.refresh.clicked.connect(self.refresh_ports)
        serial_layout.addWidget(self.port, 1)
        serial_layout.addWidget(self.refresh)
        self.source_stack.addWidget(serial_group)
        self.flow.addWidget(self.source_stack)
        self.axis = W.QComboBox()
        self.axis.addItems(["X axis", "Y axis", "Z axis"])
        self.flow.addWidget(self.control_group("Axis", self.axis))
        self.settings = W.QPushButton("Settings")
        self.settings.clicked.connect(self.configure)
        self.flow.addWidget(self.settings)
        self.start_button = W.QPushButton("Start")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self.start_stop)
        self.flow.addWidget(self.start_button)
        outer.addWidget(toolbar)
        # Diagnostic text lives in Details, outside the main monitor layout.
        self.diagnostic_summary = W.QWidget(self)
        self.diagnostic_summary.hide()
        diagnostic_layout = W.QVBoxLayout(self.diagnostic_summary)
        diagnostic_layout.setContentsMargins(0, 0, 0, 0)
        self.model_label = ElidedLabel("Model: No checkpoint")
        self.select_model = W.QPushButton("Load model")
        self.select_model.clicked.connect(self.choose_model)
        diagnostic_layout.addWidget(self.model_label)
        self.notice = W.QLabel()
        self.notice.setObjectName("notice")
        self.notice.setWordWrap(True)
        self.notice.hide()
        diagnostic_layout.addWidget(self.notice)
        self.tabs = W.QTabWidget()
        outer.addWidget(self.tabs, 1)
        self.scroll = W.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.monitor = W.QWidget()
        self.monitor.setObjectName("surface")
        monitor_layout = W.QVBoxLayout(self.monitor)
        monitor_layout.setContentsMargins(0, 10, 2, 8)
        monitor_layout.setSpacing(10)
        self.features_grid = FeatureGrid()
        self.views = self.features_grid.views
        self.views[2].setToolTip("CWT numeric scales from the checkpoint config; training rate is not verified rig sample timing. No resampling or physical-Hz claim.")
        monitor_layout.addWidget(self.features_grid)
        self.window_label = W.QLabel("Waiting for data")
        monitor_layout.addWidget(self.window_label)
        self.lower = W.QWidget()
        self.lower_grid = W.QGridLayout(self.lower)
        self.lower_grid.setContentsMargins(0, 0, 0, 0)
        self.lower_grid.setSpacing(12)
        self.raw_group = W.QGroupBox("Raw vibration")
        raw_layout = W.QVBoxLayout(self.raw_group)
        rawbar = W.QHBoxLayout()
        self.raw_mode = W.QComboBox()
        self.raw_mode.addItems(["Window", "Live"])
        self.raw_mode.currentTextChanged.connect(self.update_raw)
        self.raw_context = W.QLabel("Window · Waiting for data")
        self.raw_context.setObjectName("muted")
        rawbar.addWidget(self.raw_mode)
        rawbar.addWidget(self.raw_context, 1)
        raw_layout.addLayout(rawbar)
        self.raw_plot = Plot()
        raw_layout.addWidget(self.raw_plot)
        self.prediction_group = W.QGroupBox("Prediction")
        pred_layout = W.QVBoxLayout(self.prediction_group)
        self.prediction = PredictionView()
        pred_layout.addWidget(self.prediction)
        self.lower_columns = 0
        self.reflow_lower(900)
        monitor_layout.addWidget(self.lower)
        monitor_layout.addStretch()
        self.scroll.setWidget(self.monitor)
        integration = W.QWidget()
        integration_bar = FlowLayout(integration)
        integration_bar.setContentsMargins(0,0,0,0)
        self.catalog = W.QComboBox()
        self.catalog.addItem("Choose checkpoint…", None)
        try:
            for item in load_json(resource_root()/"configs/model/catalog.json")["models"]:
                self.catalog.addItem(item["name"], str(resource_root()/"configs/model"/item["manifest"]))
        except OSError:
            pass
        self.catalog.setMinimumWidth(100)
        self.catalog.setMaximumWidth(300)
        self.catalog.currentIndexChanged.connect(lambda: self.load_manifest(self.catalog.currentData()) if self.catalog.currentData() else None)
        self.sensor_button = W.QPushButton("Sensor setup")
        self.sensor_button.clicked.connect(self.open_sensor_setup)
        self.compare_button = W.QPushButton("Compare models")
        self.compare_button.clicked.connect(self.open_compare)
        self.signal_label = W.QLabel("Signal: Legacy axis · no calibration")
        integration_bar.addWidget(self.catalog)
        integration_bar.addWidget(self.select_model)
        integration_bar.addWidget(self.sensor_button)
        integration_bar.addWidget(self.compare_button)
        self.signal_label.setWordWrap(True)
        diagnostic_layout.addWidget(self.signal_label)
        monitor_layout.insertWidget(0,integration)
        self.tabs.addTab(self.scroll, "Monitor")
        history_page = W.QWidget()
        history_layout = W.QVBoxLayout(history_page)
        self.follow = W.QCheckBox("Follow latest window")
        self.follow.setChecked(True)
        self.follow.toggled.connect(self.follow_changed)
        history_layout.addWidget(self.follow)
        note = W.QLabel("Last 250 windows · Full history is saved with the session.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        history_layout.addWidget(note)
        self.table = W.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Window", "Samples", "Status", "Class / reason", "Processing ms"])
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        for i, width in enumerate((80, 145, 135, 260)):
            self.table.setColumnWidth(i, width)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.cellClicked.connect(self.select_window)
        history_layout.addWidget(self.table, 1)
        self.tabs.addTab(history_page, "History")
        footer = W.QHBoxLayout()
        self.status = ElidedLabel("Ready")
        self.details_button = W.QPushButton("Details")
        self.details_button.clicked.connect(self.open_details)
        self.export_button = W.QPushButton("Export")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_session)
        footer.addWidget(self.status, 1)
        footer.addWidget(self.details_button)
        footer.addWidget(self.export_button)
        outer.addLayout(footer)
        self.mutable = [self.mode, self.port, self.refresh, self.axis, self.browse, self.select_model, self.catalog, self.sensor_button, self.compare_button]
        self.mode.currentIndexChanged.connect(self.update_mode)
        self.refresh_ports()
        self.port.setCurrentText(self.device.get("port", "") or self.port.currentText())
        self.axis.setCurrentIndex("xyz".index(self.device["axis"]))
        self.mode.setCurrentText(self.restored_mode)
        example = resource_root()/"examples/esp32_capture_921600.txt"
        if not example.exists():
            example = resource_root()/"esp32_capture_921600.txt"
        if example.exists():
            self.set_source(example)
        else:
            self.file.setText("No recording selected")
        self.update_mode()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(100)
        self.scroll.viewport().installEventFilter(self)
        self.preferences_ready = True
        self.axis.currentIndexChanged.connect(self.persist_controls)
        self.port.activated.connect(self.persist_controls)
        self.port.lineEdit().editingFinished.connect(self.persist_controls)
        self.refresh_preferences_notice()

    @staticmethod
    def control_group(label, widget):
        group = W.QWidget()
        layout = W.QHBoxLayout(group)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(W.QLabel(label))
        layout.addWidget(widget)
        return group

    def eventFilter(self, obj, event):
        if obj is self.scroll.viewport() and event.type() == QtCore.QEvent.Type.Resize:
            self.features_grid.viewport_height = event.size().height()
            self.features_grid.reflow(self.features_grid.width())
            self.reflow_lower(event.size().width())
        return super().eventFilter(obj, event)

    def reflow_lower(self, width):
        cols = 2 if width >= 760 else 1
        if cols == self.lower_columns:
            return
        for w in (self.raw_group, self.prediction_group):
            self.lower_grid.removeWidget(w)
        self.lower_grid.addWidget(self.raw_group, 0, 0)
        self.lower_grid.addWidget(self.prediction_group, 0 if cols == 2 else 1, 1 if cols == 2 else 0)
        self.lower_grid.setColumnStretch(0, 3 if cols == 2 else 1)
        self.lower_grid.setColumnStretch(1, 2 if cols == 2 else 0)
        self.lower_columns = cols

    def update_mode(self):
        self.source_stack.setCurrentIndex(1 if self.mode.currentText() == "Serial" else 0)
        self.flow.invalidate()
        self.persist_controls()

    def preference_state(self, device=None, feature=None, device_source=None, feature_source=None, root=None):
        fs = deepcopy(feature_source if feature_source is not None else self.feature_source)
        if fs["kind"] == "model":
            fs.update(kind="custom", name="Last model feature snapshot (model not restored)")
        return {"device": deepcopy(device if device is not None else self.device),
                "feature": deepcopy(feature if feature is not None else self.feature),
                "device_source": deepcopy(device_source if device_source is not None else self.device_source),
                "feature_source": fs, "data_root": str(Path(root or self.root).resolve()),
                "mode": self.mode.currentText()}

    def refresh_preferences_notice(self):
        if self.preference_warnings and not self.session:
            self.notice.setText("Saved settings need attention — review Settings.")
            self.notice.setToolTip("\n".join(self.preference_warnings))
            self.notice.show()
        elif not self.session and not self.last_model_error:
            self.notice.hide()

    def persist_controls(self, *args):
        if not self.preferences_ready or (self.session and not self.session.done.is_set()):
            return
        self.device.update(axis="xyz"[self.axis.currentIndex()], port=self.port.currentText())
        if self.preference_warnings:
            return  # Require an explicit Apply before replacing an unreadable preference file.
        try:
            self.preferences.save(self.preference_state())
        except Exception as e:
            self.preference_warnings = [f"Current settings are applied but could not be saved: {e}"]
            self.refresh_preferences_notice()

    def commit_configuration(self, device, feature, device_source, feature_source, root):
        validate_device(device)
        validate_feature(feature)
        try:
            root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=root):
                pass
        except OSError as e:
            raise ValueError(f"Writable data folder {root}: {e}") from e
        state = self.preference_state(device, feature, device_source, feature_source, root)
        self.preferences.save(state)  # Commit the durable file before changing live configuration.
        self.device, self.feature, self.root = deepcopy(device), deepcopy(feature), root
        self.device_source, self.feature_source = deepcopy(device_source), deepcopy(feature_source)
        self.preference_warnings = []
        blocker = QtCore.QSignalBlocker(self.axis)
        self.axis.setCurrentIndex("xyz".index(device["axis"]))
        del blocker
        self.refresh_preferences_notice()

    def set_source(self, path):
        self.source_path = str(path)
        self.file.setText(Path(path).name)
        self.file.setToolTip(self.source_path)

    def refresh_ports(self):
        current = self.port.currentText()
        self.port.clear()
        for port in list_ports.comports():
            self.port.addItem(port.device)
            self.port.setItemData(self.port.count()-1, port.description, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.port.setCurrentText(current or self.port.currentText())

    def choose_file(self):
        path, _ = W.QFileDialog.getOpenFileName(self, "Open recording", str(self.root), "Raw streams (*.txt *.csv *.stream *.bin);;All files (*)")
        if path:
            self.set_source(path)

    def configuration_details(self):
        rig = bool(self.model and getattr(self.model,"backend_type",None)=="rig_extra_trees_v1")
        return {"device": dict(self.device, axis="xyz"[self.axis.currentIndex()], port=self.port.currentText()), "features": self.feature,
                "model": self.model.snapshot if self.model else None, "experimental_enabled": self.experimental_enabled,
                "preview_channels": ["gasf", "gadf", "cwt"],
                "model_channel_order": None if rig else self.feature["channel_order"],
                "model_input_shape": [18] if rig else [1,self.feature["window"]] if self.feature["channel_order"]==["raw1d"] else [len(self.feature["channel_order"]), self.feature["image_size"], self.feature["image_size"]],
                "model_input": "XYZ statistical features; GASF/GADF/CWT are signed Z previews only" if rig else "selected signal",
                "signal_profile": self.signal_profile or {"mode":"legacy"},
                "source": self.port.currentText() if self.mode.currentText() == "Serial" else self.source_path,
                "data_folder": str(self.root),
                "applied_sources": {"device": self.device_source, "feature": self.feature_source},
                "preferences_file": str(self.preferences.path), "preference_warnings": self.preference_warnings,
                "limits": "Training rate, declared ODR, serial record cadence and verified new-sample rate are separate. No resampling. Physical axes/calibration and rig model effectiveness remain unverified. Probabilities are uncalibrated model outputs, not accuracy."}

    def build_settings_dialog(self):
        from .settings import SettingsDialog
        return SettingsDialog(self)

    def refresh_signal_label(self):
        mode=(self.signal_profile or {"mode":"legacy"})["mode"]
        if self.model and getattr(self.model,"backend_type",None)=="rig_extra_trees_v1":
            self.signal_label.setText("Signal: Signed Z preview · XYZ model input")
        else:
            self.signal_label.setText("Signal: "+mode.title()+" · "+("provisional" if mode!="legacy" else "no calibration"))

    def open_sensor_setup(self):
        if self.loading or (self.session and not self.session.done.is_set()):return
        from .integration_ui import SensorSetup
        dialog=SensorSetup(self);dialog.exec();dialog.deleteLater()

    def open_compare(self):
        if self.loading or (self.session and not self.session.done.is_set()):return
        if self.mode.currentText()=="Serial":self.alert("Compare models is offline only. Open a saved recording.");return
        from .integration_ui import CompareDialog
        dialog=CompareDialog(self);dialog.exec();dialog.deleteLater()

    def signal_for_new_session(self):
        from copy import deepcopy
        from .sensor import SignalProcessor
        if self.mode.currentText()!="Serial":
            meta=Path(self.source_path).parent/"session.json"
            if meta.is_file():
                saved=load_json(meta)
                if saved.get("signal_profile"):
                    profile=deepcopy(saved["signal_profile"])
                    checked=deepcopy(profile)
                    if self.model and getattr(self.model,"backend_type",None)=="rig_extra_trees_v1" and checked.get("mode")=="script_signed_z":
                        checked["mode"]="vertical"
                    SignalProcessor(checked,self.device)
                    return profile
        profile=deepcopy(self.signal_profile)
        if profile:
            profile["axis"]="xyz"[self.axis.currentIndex()]
            if profile["mode"]=="vertical":
                if W.QMessageBox.question(self,"Confirm mounted baseline","Same sensor, calibration and unchanged mounting as the baseline? If anything changed, measure a new baseline.") != W.QMessageBox.StandardButton.Yes:
                    raise ValueError("Baseline reuse not confirmed; remeasure in Sensor setup")
                profile["mounting_confirmed"]=True
            SignalProcessor(profile,self.device)
        return profile

    def configure(self):
        self.settings_dialog = self.build_settings_dialog()
        self.settings_dialog.exec()
        self.settings_dialog.deleteLater()
        self.settings_dialog = None

    def set_experimental(self, checked):
        if self.session and not self.session.done.is_set():
            return
        self.experimental_enabled = bool(checked)
        self.update_prediction()
        if self.settings_dialog:
            self.settings_dialog.config_details.setPlainText(json.dumps(self.configuration_details(), indent=2))

    def choose_model(self):
        if self.loading or (self.session and not self.session.done.is_set()):
            return
        path, _ = W.QFileDialog.getOpenFileName(self, "Load verified model manifest", str(self.root/"configs/model"), "JSON (*.json)")
        if path:
            self.load_manifest(path)

    def load_manifest(self, path):
        if self.loading or (self.session and not self.session.done.is_set()):
            return
        self.loading = True
        self.pending_manifest_path = str(Path(path).resolve())
        self.last_model_error = None
        self.experimental_enabled = False
        self.start_button.setEnabled(False)
        self.set_controls_enabled(False)
        self.status.setText("Loading model")
        if self.settings_dialog:
            self.settings_dialog.config_page.setEnabled(False)
            self.settings_dialog.model_page.setEnabled(False)
            self.settings_dialog.optin.setChecked(False)
            self.settings_dialog.optin.setEnabled(False)
            self.settings_dialog.model_load.setEnabled(False)
        def load():
            try:
                from .inference import Inference
                self.mailbox.put(("model", Inference(path)))
            except Exception as e:
                logging.exception("Model loading failed")
                self.mailbox.put(("error", str(e)))
        threading.Thread(target=load, daemon=True).start()

    def unload_model(self):
        if self.loading or (self.session and not self.session.done.is_set()):
            return
        self.model = None
        if self.feature_source["kind"] == "model":
            self.feature_source.update(kind="custom", name="Feature snapshot from previous model")
        self.last_model_error = None
        self.experimental_enabled = False
        self.model_label.setText("Model: No checkpoint")
        self.update_prediction()
        self.persist_controls()
        self.refresh_model_settings()

    def refresh_model_settings(self):
        if self.settings_dialog:
            self.settings_dialog.reset_draft()

    def specimen_dialog(self):
        dlg = W.QDialog(self)
        dlg.setWindowTitle("Session metadata")
        dlg.resize(min(700, max(330, self.width()-32)), min(530, max(260, self.height()-40)))
        layout = W.QVBoxLayout(dlg)
        area = W.QScrollArea()
        area.setWidgetResizable(True)
        page = W.QWidget()
        form = W.QFormLayout(page)
        form.setRowWrapPolicy(W.QFormLayout.RowWrapPolicy.WrapLongRows)
        area.setWidget(page)
        layout.addWidget(area, 1)
        fields = {}
        for key, title in [("true_label", "True label (unknown / Normal / B / IR / OR)"), ("specimen_id", "Bearing / specimen ID"),
                           ("mounting", "Mounting / physical axis"), ("rpm", "Measured RPM"), ("load_motor", "Load / motor condition"),
                           ("fault_method_size", "Fault creation / dimensions"), ("evaluation_split", "Development / held-out evaluation")]:
            fields[key] = W.QLineEdit("unknown")
            form.addRow(title, fields[key])
        metadata_note = W.QLabel("Metadata is saved separately and never fed to the model.")
        metadata_note.setWordWrap(True)
        form.addRow(metadata_note)
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok | W.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)
        return {k: v.text() for k, v in fields.items()} if dlg.exec() else None

    def set_controls_enabled(self, enabled):
        for w in self.mutable:
            w.setEnabled(enabled)

    def start_stop(self):
        if self.session and not self.session.done.is_set():
            self.session.stop()
            self.start_button.setEnabled(False)
            self.status.setText("Stopping")
            return
        mode = {"Replay": "replay", "Offline analysis": "offline", "Serial": "serial"}[self.mode.currentText()]
        source = self.port.currentText().strip() if mode == "serial" else self.source_path
        if not source or (mode != "serial" and not Path(source).is_file()):
            self.alert("Select a recording or serial port. Check the CP210x driver if the device is missing.")
            return
        specimen = self.specimen_dialog()
        if specimen is None:
            return
        try:
            device = dict(self.device, axis="xyz"[self.axis.currentIndex()], port=self.port.currentText())
            self.persist_controls()
            self.session = Session(self.root, device, self.feature, source, mode, self.model, self.experimental_enabled, specimen,
                                   config_sources={"device": self.device_source, "feature": self.feature_source}, signal_profile=self.signal_for_new_session()).start()
            self.last_packet = self.displayed_packet = None
            self.last_snapshot = None
            self.selection_generation += 1
            self.follow.setChecked(True)
            self.raw_mode.setCurrentText("Window")
            self.set_controls_enabled(False)
            self.start_button.setText("Stop")
            self.export_button.setEnabled(False)
            self.window_label.setText("Waiting for data")
            self.notice.hide()
            for v in self.views:
                v.clear()
            self.update_prediction()
            self.tabs.setCurrentIndex(0)
        except Exception as e:
            self.alert(str(e))

    def follow_changed(self, checked):
        self.last_packet = None
        if checked:
            self.selection_generation += 1

    def show_packet(self, packet):
        self.displayed_packet = packet
        row = packet["row"]
        for view, a in zip(self.views, packet["tensor"]):
            view.set_array(a)
        self.window_label.setText(f"Window {row['window_id']} · Samples {row['start_sample']}–{row['end_sample']}")
        self.update_raw()
        self.update_prediction()

    def update_raw(self, *args):
        live = self.raw_mode.currentText() == "Live"
        self.raw_plot.fixed = live
        if live:
            self.raw_plot.xy = self.last_snapshot["raw"] if self.last_snapshot else []
            state = self.last_snapshot["state"] if self.last_snapshot else "Ready"
            self.raw_context.setText("Live · Capture ended" if self.last_snapshot and self.last_snapshot["done"] else f"Live · {state}")
        elif self.displayed_packet:
            r = self.displayed_packet["row"]
            self.raw_plot.xy = list(zip(range(r["start_sample"], r["end_sample"]+1), self.displayed_packet["raw"]))
            self.raw_context.setText(f"Window {r['window_id']} · Matches features")
        else:
            self.raw_plot.xy = []
            self.raw_context.setText("Window · Waiting for data")
        self.raw_plot.update()

    def update_prediction(self):
        row = self.displayed_packet["row"] if self.displayed_packet else None
        model = self.session.model if self.session else self.model
        order = model.labels if model else list((row or {}).get("prediction", {}).get("probabilities", {}))
        loaded = model is not None
        enabled = self.session.experimental if self.session else self.experimental_enabled
        self.prediction.show_result(row, order, loaded, enabled)
        if row and not row.get("prediction") and self.model and self.session and self.model is not self.session.model:
            self.prediction.title.setText("No prediction for this window")
            self.prediction.subtitle.setText("Start a new session to use the loaded model.")
        name = self.model.manifest["architecture"] if self.model else "No checkpoint"
        if self.model and self.model.manifest.get("training_revision_status")=="unknown":
            name += " · training revision unknown"
        suffix = " · Next session" if row and self.session and self.model is not self.session.model else ""
        self.model_label.setText(f"Model: {name}{suffix}")

    @staticmethod
    def status_name(status):
        return {"features_only": "Feature preview", "predicted": "Predicted", "invalid_window": "Invalid window", "skipped": "Skipped", "failed": "Failed"}.get(status, status)

    def operational_notice(self, s):
        c = s["counts"]
        if s["error"]:
            return "Disconnected — previous results retained. See Details." if s.get("disconnected") else "Error — see Details."
        if self.last_model_error:
            return "Model could not be loaded — see Details."
        if c.get("failed", 0):
            return "Processing failed — see Details."
        qc = s.get("qc_context", {})
        invalid = max(0, c.get("invalid", 0)-c.get("startup_framing_recovery", 0)-c.get("stop_truncated_tail", 0))
        flags = max(0, c.get("device_error_flags", 0)-c.get("startup_flag_frames", 0))
        if invalid or c.get("invalid_window", 0) or flags:
            return "Invalid data detected — see Details."
        if c.get("status_overrun_increases", 0) or c.get("status_queue_drop_increases", 0):
            return "Device error counter increased — see Details."
        if c.get("status_counter_resets", 0):
            return "Device counter reset — see Details."
        if any(c.get(k, 0) for k in ("gap", "backward_or_reset", "duplicate", "sequence_gap")):
            return "Data gap detected — see Details."
        if c.get("skipped", 0):
            return "Windows skipped — see Details."
        if s["queue_size"] > 1:
            return "Processing backlog — see Details."
        if not s["done"] and self.session.mode == "serial":
            last = s.get("last_data_at")
            if last and time.perf_counter()-last > min(1., self.session.device["timeout_s"]):
                return "No new data — previous result shown. See Details."
            if s["latest"] and s["latest"].get("stale"):
                return "Waiting for a valid window — previous result shown. See Details."
        if c.get("startup_framing_recovery", 0) or c.get("startup_flag_frames", 0):
            return "Startup warnings recorded (recovered) — see Details." if qc.get("startup_recovered") else "Startup warnings — waiting for a valid window. See Details."
        if c.get("device_overrun_history", 0):
            return "Device overrun history recorded — see Details."
        if self.preference_warnings:
            return "Saved settings need attention — review Settings."
        return ""

    def poll(self):
        while not self.mailbox.empty():
            kind, payload = self.mailbox.get_nowait()
            if kind in ("model", "error"):
                self.loading = False
                self.start_button.setEnabled(True)
                self.set_controls_enabled(True)
                if self.settings_dialog:
                    self.settings_dialog.config_page.setEnabled(True)
                    self.settings_dialog.model_page.setEnabled(True)
                    self.settings_dialog.optin.setEnabled(True)
                    self.settings_dialog.model_load.setEnabled(True)
            if kind == "model":
                self.model = payload
                self.feature = payload.features
                fp = Path(self.pending_manifest_path).parent / payload.manifest.get("feature_config", payload.manifest.get("preview_config", ""))
                self.feature_source = {"kind": "model", "name": payload.manifest["architecture"],
                                       "path": str(fp) if fp.is_file() else "", "sha256": digest(fp) if fp.is_file() else None}
                self.experimental_enabled = False
                self.persist_controls()
                self.model_label.setText(f"Model: {payload.manifest['architecture']} · {payload.manifest['input_type'].upper()}"+(" · training revision unknown" if payload.manifest.get("training_revision_status")=="unknown" else ""))
                self.refresh_signal_label()
                if self.settings_dialog:
                    self.settings_dialog.optin.setChecked(False)
                    self.settings_dialog.model_name.setText(self.model_label.text())
                self.status.setText("Ready")
                if payload.fallback:
                    self.notice.setText(payload.fallback)
                    self.notice.show()
                self.update_prediction()
                self.refresh_model_settings()
            elif kind == "window":
                self.window_loading = False
                generation, packet = payload
                if generation == self.selection_generation and not self.follow.isChecked():
                    self.show_packet(packet)
                    self.tabs.setCurrentIndex(0)
            else:
                if kind == "error":
                    self.last_model_error = str(payload)
                    self.status.setText("Error")
                if kind == "window_error":
                    self.window_loading = False
                self.alert(payload)
        if not self.session:
            if self.last_model_error:
                self.notice.setText("Model could not be loaded — see Details.")
                self.notice.show()
            elif self.preference_warnings:
                self.refresh_preferences_notice()
            self.refresh_details()
            return
        s = self.session.snapshot()
        self.last_snapshot = s
        packet = s["latest"]
        if packet and self.follow.isChecked() and packet is not self.last_packet:
            self.show_packet(packet)
            self.last_packet = packet
        if self.raw_mode.currentText() == "Live":
            self.update_raw()
        message = self.operational_notice(s)
        self.notice.setText(message)
        self.notice.setToolTip(s["error"] or message)
        self.notice.setVisible(bool(message))
        state = s["state"]
        if not self.follow.isChecked() and self.displayed_packet:
            state = f"History · Window {self.displayed_packet['row']['window_id']} | Session {state}"
        self.status.setText(state)
        history = sorted(s["history"], key=lambda r: r["window_id"])
        key = (self.session.id, len(history), history[-1]["window_id"] if history else 0)
        if self.table.property("history_key") != key:
            self.table.setRowCount(len(history))
            for i, r in enumerate(history):
                cells = [str(r["window_id"]), f"{r['start_sample']}–{r['end_sample']}", self.status_name(r["status"]), r.get("prediction", {}).get("class", r.get("reason", "")), f"{r.get('processing_ms', 0):.1f}"]
                for j, value in enumerate(cells):
                    self.table.setItem(i, j, W.QTableWidgetItem(value))
            self.table.setProperty("history_key", key)
            if self.follow.isChecked():
                self.table.scrollToBottom()
        if s["done"] and not self.loading:
            self.set_controls_enabled(True)
            self.start_button.setEnabled(True)
            self.start_button.setText("Start")
            self.export_button.setEnabled(True)
        self.refresh_details()

    def select_window(self, row, col):
        if self.window_loading or not self.session or not self.table.item(row, 0):
            return
        target = int(self.table.item(row, 0).text())
        record = next((r for r in self.session.snapshot()["history"] if r["window_id"] == target), None)
        if not record or record["status"] in ("skipped", "failed"):
            self.alert("No feature result for this window. Analyze its raw stream offline.")
            return
        self.follow.setChecked(False)
        self.raw_mode.setCurrentText("Window")
        self.window_loading = True
        self.selection_generation += 1
        generation, session = self.selection_generation, self.session
        def load():
            try:
                import csv
                start,end=record["start_sample"],record["end_sample"]
                values=[]
                with (session.path/"signals.csv").open(newline="",encoding="utf-8") as stream:
                    for line in csv.DictReader(stream):
                        number=int(line["sample"])
                        if number<start:continue
                        if number>end:break
                        if number!=start+len(values):raise ValueError("Recorded window has a sample gap")
                        values.append(float(line["selected_g"]))
                if len(values)!=session.feature["window"]:raise ValueError("Recorded window incomplete")
                raw=np.asarray(values,dtype=np.float32)
                self.mailbox.put(("window", (generation, {"row": record, "tensor": Features(session.feature)(raw), "raw": raw, "historical": True})))
            except Exception as e:
                self.mailbox.put(("window_error", str(e)))
        threading.Thread(target=load, daemon=True).start()

    def detail_text(self):
        if not self.session:
            return {"state": "Error" if self.last_model_error else "Ready", "source": self.source_path, "window": None, "model_error": self.last_model_error}
        s = self.last_snapshot or self.session.snapshot()
        row = self.displayed_packet["row"] if self.displayed_packet else None
        rate = None
        if len(s["raw"]) > 1:
            span = s["raw"][-1][0]-s["raw"][0][0]
            if span > 0:
                rate = (len(s["raw"])-1)/span
        return {"session": self.session.id, "state": s["state"], "source": self.session.source,
                "error": s["error"], "counts": s["counts"], "queue_size": s["queue_size"], "queue_age_s": s["queue_age_s"],
                "qc_context": s.get("qc_context"),
                "model_error": self.last_model_error,
                "serial_record_cadence_per_s": rate, "verified_new_sensor_samples_per_s": self.session.device.get("verified_new_sample_rate_hz"),
                "display": "History" if not self.follow.isChecked() else s["state"], "displayed_window": row,
                "started_utc": self.session.meta["started_utc"], "finished_utc": self.session.meta.get("finished_utc"),
                "summary": self.session.meta.get("summary"), "session_folder": str(self.session.path)}

    def open_details(self):
        if self.details_dialog is None:
            dlg = W.QDialog(self)
            dlg.setWindowTitle("Details")
            dlg.resize(min(760, max(330, self.width()-32)), min(620, max(260, self.height()-40)))
            layout = W.QVBoxLayout(dlg)
            layout.addWidget(self.diagnostic_summary)
            self.diagnostic_summary.show()
            tabs = W.QTabWidget()
            self.details_text = W.QPlainTextEdit()
            self.details_config = W.QPlainTextEdit()
            for widget in (self.details_text, self.details_config):
                widget.setReadOnly(True)
            tabs.addTab(self.details_text, "Session / QC")
            tabs.addTab(self.details_config, "Configuration")
            layout.addWidget(tabs, 1)
            folder = W.QPushButton("Open data folder")
            folder.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.root))))
            layout.addWidget(folder)
            close = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Close)
            close.rejected.connect(dlg.hide)
            layout.addWidget(close)
            self.details_dialog = dlg
        self.refresh_details(force=True)
        self.details_dialog.show()
        self.details_dialog.raise_()

    def refresh_details(self, force=False):
        if not self.details_dialog or (not force and not self.details_dialog.isVisible()):
            return
        config = {"device": self.session.device, "features": self.session.feature, "model": self.session.meta["model"], "policies": self.session.meta["policies"],
                  "input": "XYZ statistical features" if self.session.rig_backend else "selected signal per model manifest",
                  "preview": "Signed Z GASF/GADF/CWT; not model input" if self.session.rig_backend else "GASF/GADF/CWT of selected signal",
                  "evaluated_scope": "Motor running at fixed low setting; motor OFF and new bearings untested" if self.session.rig_backend else "Rig-domain unvalidated"} if self.session else self.configuration_details()
        for widget, data in ((self.details_text, self.detail_text()), (self.details_config, config)):
            text = json.dumps(data, indent=2, allow_nan=False)
            if widget.toPlainText() != text:
                scroll = widget.verticalScrollBar().value()
                widget.setPlainText(text)
                widget.verticalScrollBar().setValue(scroll)

    def export_session(self):
        if not self.session or not self.session.done.is_set():
            self.alert("Stop and finalize a session before export.")
            return
        dest, _ = W.QFileDialog.getSaveFileName(self, "Export session", str(self.root/f"{self.session.id}.zip"), "ZIP (*.zip)")
        if dest:
            try:
                if Path(dest).resolve().is_relative_to(self.session.path.resolve()):
                    raise ValueError("Export outside the session folder")
                with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
                    for p in self.session.path.iterdir():
                        if p.is_file():
                            z.write(p, f"{self.session.id}/{p.name}")
                self.status.setText("Exported")
            except Exception as e:
                self.alert(str(e))

    def alert(self, message):
        W.QMessageBox.warning(self, "Bearing Diagnostics", str(message))

    def closeEvent(self, event):
        if self.session and not self.session.done.is_set():
            self.session.stop()
            self.status.setText("Stopping")
            event.ignore()
        else:
            self.persist_controls()
            if self.details_dialog:
                self.details_dialog.close()
            event.accept()
