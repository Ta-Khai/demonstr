"""Settings drafts are isolated until a successful atomic Apply."""
from copy import deepcopy
import json
from pathlib import Path
from PySide6 import QtCore, QtWidgets as W
from .config import load_json, resource_root, validate_device
from .preferences import profile_source, source_label, validated_feature as validate_feature


class SettingsDialog(W.QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.setWindowTitle("Settings")
        self.resize(min(760, max(330, owner.width()-32)), min(640, max(260, owner.height()-40)))
        layout = W.QVBoxLayout(self)
        self.tabs = W.QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.config_page = W.QWidget()
        self.config_page.setObjectName("surface")
        form = W.QFormLayout(self.config_page)
        form.setRowWrapPolicy(W.QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.applied_label = W.QLabel()
        self.applied_label.setWordWrap(True)
        form.addRow("Applied", self.applied_label)
        self.device_path, self.feature_path = W.QLineEdit(), W.QLineEdit()
        self.feature_row = None
        for title, field, folder in (("Device profile JSON", self.device_path, "device"), ("Feature profile JSON", self.feature_path, "model")):
            row = W.QWidget()
            box = W.QHBoxLayout(row)
            box.setContentsMargins(0, 0, 0, 0)
            box.addWidget(field, 1)
            button = W.QPushButton("Browse")
            box.addWidget(button)
            button.clicked.connect(lambda checked=False, f=field, k=folder: self.browse(f, k))
            form.addRow(title, row)
            if folder == "model":
                self.feature_row = row
        self.window_size, self.stride_size = W.QSpinBox(), W.QSpinBox()
        self.window_size.setRange(16, 65536)
        self.stride_size.setRange(1, 65536)
        self.data_root = W.QLineEdit()
        form.addRow("Window (samples)", self.window_size)
        form.addRow("Stride (samples)", self.stride_size)
        form.addRow("Writable data folder", self.data_root)
        note = W.QLabel("Browse edits a draft. Apply validates and saves it. Clearing a source path keeps the applied snapshot as Custom. Model feature settings are locked.")
        note.setWordWrap(True)
        form.addRow(note)
        area = W.QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(self.config_page)
        self.tabs.addTab(area, "Configuration")
        self.model_page = W.QWidget()
        self.model_page.setObjectName("surface")
        model_layout = W.QVBoxLayout(self.model_page)
        self.model_name = W.QLabel(owner.model_label.text())
        self.model_name.setWordWrap(True)
        self.model_load = W.QPushButton("Load model manifest")
        self.model_clear = W.QPushButton("Clear model")
        self.optin = W.QCheckBox("Enable Experimental / Unvalidated inference")
        self.optin.setChecked(owner.experimental_enabled)
        self.optin.toggled.connect(owner.set_experimental)
        self.model_load.clicked.connect(lambda: self.model_action(owner.choose_model))
        self.model_clear.clicked.connect(self.clear_model)
        for widget in (self.model_name, self.model_load, self.model_clear, self.optin):
            model_layout.addWidget(widget)
        explanation = W.QLabel("Rig Extra Trees v1 uses 18 calibrated XYZ statistics; GASF/GADF/CWT show signed Z only. It supports Normal, IR and OR; B is not supported. Evaluated with motor running at a fixed low setting. DL models retain their own GASF/CWT, GADF or raw1D inputs. Loading/clearing/restart resets Experimental opt-in. Rig scope and physical sampling rate remain limited/unverified.")
        explanation.setWordWrap(True)
        model_layout.addWidget(explanation)
        model_layout.addStretch()
        model_area = W.QScrollArea()
        model_area.setWidgetResizable(True)
        model_area.setWidget(self.model_page)
        self.tabs.addTab(model_area, "Model settings")
        self.config_details = W.QPlainTextEdit()
        self.config_details.setReadOnly(True)
        self.tabs.addTab(self.config_details, "Configuration details")
        self.apply_status = W.QLabel()
        self.apply_status.setWordWrap(True)
        self.apply_status.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.apply_status)
        buttons = W.QHBoxLayout()
        buttons.addStretch()
        self.apply_button = W.QPushButton("Apply configuration")
        self.apply_button.setObjectName("primary")
        self.apply_button.clicked.connect(self.apply_draft)
        self.close_button = W.QPushButton("Close")
        self.close_button.clicked.connect(self.reject)
        buttons.addWidget(self.apply_button)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)
        self.fields = (self.device_path, self.feature_path, self.window_size, self.stride_size, self.data_root)
        self.reset_draft()
        for field in (self.device_path, self.feature_path, self.data_root):
            field.textChanged.connect(self.draft_changed)
        self.window_size.valueChanged.connect(self.draft_changed)
        self.stride_size.valueChanged.connect(self.draft_changed)

    def signature(self):
        return (self.device_path.text(), self.feature_path.text(), self.window_size.value(), self.stride_size.value(), self.data_root.text())

    def is_dirty(self):
        return self.signature() != self.applied_signature

    def message(self, text, error=False):
        self.apply_status.setText(text)
        self.apply_status.setStyleSheet("color:#e6c482;" if error else "color:#bdd4d9;")

    def reset_draft(self):
        m = self.owner
        blockers = [QtCore.QSignalBlocker(f) for f in self.fields]
        self.device_path.setText(m.device_source.get("path", ""))
        self.feature_path.setText(m.feature_source.get("path", ""))
        self.device_path.setPlaceholderText(source_label(m.device_source).split("\n")[0])
        self.feature_path.setPlaceholderText(source_label(m.feature_source).split("\n")[0])
        self.window_size.setValue(m.feature["window"])
        self.stride_size.setValue(m.feature["stride"])
        self.data_root.setText(str(m.root))
        self.applied_signature = self.signature()
        self.applied_label.setText(source_label(m.device_source)+"\n"+source_label(m.feature_source)+f"\n{m.device['protocol']} · Axis {m.device['axis'].upper()} · Window {m.feature['window']} / stride {m.feature['stride']}")
        self.config_details.setPlainText(json.dumps(m.configuration_details(), indent=2))
        self.model_name.setText(m.model_label.text())
        active = bool(m.session and not m.session.done.is_set()) or m.loading
        self.config_page.setEnabled(not active)
        self.model_page.setEnabled(not active)
        self.apply_button.setEnabled(not active)
        for widget in (self.window_size, self.stride_size, self.feature_row):
            widget.setEnabled(m.model is None)
        del blockers
        warning = "\n".join(m.preference_warnings)
        self.message(warning or "Applied configuration. Browse or edit to create a draft.", bool(warning))

    def draft_changed(self, *args):
        self.message("Draft changes — not applied." if self.is_dirty() else "Applied configuration.", self.is_dirty())

    def browse(self, field, folder):
        path, _ = W.QFileDialog.getOpenFileName(self, "Choose profile (draft)", str(resource_root()/"configs"/folder), "JSON (*.json)")
        if not path:
            return
        field.setText(path)
        if folder == "model":
            try:
                f = validate_feature(load_json(path))
                self.window_size.setValue(f["window"])
                self.stride_size.setValue(f["stride"])
            except Exception as e:
                self.message(f"Draft feature profile is invalid: {path}: {e}", True)

    def prepare_draft(self):
        m = self.owner
        dp, fp = self.device_path.text().strip(), self.feature_path.text().strip()
        try:
            device = validate_device(load_json(dp)) if dp else deepcopy(m.device)
            device["axis"], device["port"] = "xyz"[m.axis.currentIndex()], m.port.currentText()
            ds = profile_source("file", device["name"], dp) if dp else deepcopy(m.device_source)
            if not dp and ds.get("path"):
                ds = profile_source("custom", device["name"])
        except Exception as e:
            raise ValueError(f"Device profile {dp or '(applied snapshot)'}: {e}") from e
        try:
            if m.model:
                feature, fs = deepcopy(m.model.features), deepcopy(m.feature_source)
            else:
                feature = validate_feature(load_json(fp)) if fp else deepcopy(m.feature)
                n, stride = self.window_size.value(), self.stride_size.value()
                # A manually typed new file supplies its own sizes unless sizes were edited.
                if fp and fp != self.applied_signature[1] and (n, stride) == self.applied_signature[2:4]:
                    n, stride = feature["window"], feature["stride"]
                custom = (n, stride) != (feature["window"], feature["stride"])
                feature.update(window=n, stride=stride)
                validate_feature(feature)
                fs = profile_source("custom" if custom else "file", "Custom feature settings" if custom else Path(fp).name, fp) if fp else deepcopy(m.feature_source)
                if not fp and (fs.get("path") or custom or fs["kind"] == "model"):
                    fs = profile_source("custom", "Custom feature settings")
        except Exception as e:
            raise ValueError(f"Feature profile {fp or '(applied snapshot)'}: {e}") from e
        return device, feature, ds, fs, Path(self.data_root.text()).expanduser().resolve()

    def apply_draft(self):
        if self.owner.loading or (self.owner.session and not self.owner.session.done.is_set()):
            self.message("Stop the session before applying settings.", True)
            return False
        try:
            values = self.prepare_draft()
            self.owner.commit_configuration(*values)
        except Exception as e:
            self.message(f"Cannot apply: {e}", True)
            return False
        self.reset_draft()
        self.message(f"Applied and saved · {self.owner.device['protocol']} · Axis {self.owner.device['axis'].upper()}\nPreferences: {self.owner.preferences.path}")
        return True

    def ask_draft_action(self):
        box = W.QMessageBox(self)
        box.setWindowTitle("Unapplied settings")
        box.setText("Apply draft settings before closing?")
        apply = box.addButton("Apply", W.QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("Discard", W.QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("Cancel", W.QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return "apply" if box.clickedButton() is apply else ("discard" if box.clickedButton() is discard else "cancel")

    def resolve_draft(self):
        if not self.is_dirty():
            return True
        action = self.ask_draft_action()
        if action == "apply":
            return self.apply_draft()
        if action == "discard":
            self.reset_draft()
            return True
        return False

    def model_action(self, action):
        if self.resolve_draft():
            action()

    def clear_model(self):
        if self.resolve_draft():
            self.owner.unload_model()
            self.optin.setChecked(False)
            self.reset_draft()

    def reject(self):
        if self.resolve_draft():
            super().reject()

    def closeEvent(self, event):
        if self.resolve_draft():
            event.accept()
        else:
            event.ignore()
