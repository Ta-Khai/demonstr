"""Sensor setup and offline comparison, with worker-owned operations."""
import json
import queue
import threading
from pathlib import Path
from PySide6 import QtCore,QtWidgets as W
from .config import resource_root,load_json
from .sensor import SignalProcessor,validate_calibration
from .session import write_json


class SensorSetup(W.QDialog):
    def __init__(self,owner):
        super().__init__(owner);self.owner=owner;self.setWindowTitle("Sensor setup — provisional");self.resize(760,600)
        self.cancel=threading.Event();self.mailbox=queue.Queue();self.busy=False
        layout=W.QVBoxLayout(self);area=W.QScrollArea();area.setWidgetResizable(True);page=W.QWidget();page.setObjectName("surface");form=W.QFormLayout(page);area.setWidget(page);layout.addWidget(area)
        self.cal=W.QLineEdit(str(resource_root()/"configs/sensor/six_pose_provisional.json"));self.baseline=W.QLineEdit();self.mount=W.QLineEdit();self.mode=W.QComboBox();self.mode.addItems(["Legacy X/Y/Z","Calibrated X/Y/Z","Vertical"])
        for title,field in (("Calibration JSON",self.cal),("Mounted baseline JSON",self.baseline)):
            row=W.QWidget();h=W.QHBoxLayout(row);h.setContentsMargins(0,0,0,0);h.addWidget(field);button=W.QPushButton("Browse");h.addWidget(button)
            button.clicked.connect(lambda checked=False,f=field:self.browse(f));form.addRow(title,row)
        form.addRow("Mounting ID",self.mount);form.addRow("Signal mode",self.mode)
        self.confirm=W.QCheckBox("I confirm the same sensor and unchanged mounting for this session")
        form.addRow(self.confirm)
        note=W.QLabel("Provisional six-pose coefficients; sensor serial unknown. After mounting, stop the motor, keep the sensor still and measure 10 seconds. First 2 seconds settle; baseline must pass continuity, clipping, gravity and multi-segment stability checks. A saved table-tilt direction is not a rig baseline. Positive Vertical follows the measured static specific-force direction. Change sensor/mount/calibration: remeasure. No resampling to training 12 kHz.");note.setWordWrap(True);form.addRow(note)
        self.measure=W.QPushButton("Measure baseline (10 s)");form.addRow(self.measure);self.measure.clicked.connect(self.measure_clicked)
        self.details=W.QPlainTextEdit();self.details.setReadOnly(True);form.addRow(self.details)
        self.status=W.QLabel("Legacy signal active. Review profiles and Apply calibration.");self.status.setWordWrap(True);layout.addWidget(self.status)
        footer=W.QHBoxLayout();self.apply=W.QPushButton("Apply calibration / signal");close=W.QPushButton("Close");footer.addWidget(self.apply);footer.addWidget(close);layout.addLayout(footer);self.apply.clicked.connect(self.apply_clicked);close.clicked.connect(self.reject)
        saved=owner.root/"settings/sensor_setup.json"
        if saved.exists():
            try:
                s=load_json(saved);self.cal.setText(s["calibration_path"]);self.baseline.setText(s.get("baseline_path",""));self.mount.setText(s.get("mounting_id",""))
                self.status.setText("Saved paths restored; signal remains Legacy until Apply. Reconfirm sensor/mounting.")
            except Exception as e:self.status.setText("Saved sensor paths unavailable: "+str(e))
        active=getattr(owner,"signal_profile",None)
        if active:
            self.mode.setCurrentIndex({"legacy":0,"calibrated":1,"vertical":2}[active["mode"]]);self.confirm.setChecked(False)
        self.timer=QtCore.QTimer(self);self.timer.timeout.connect(self.poll);self.timer.start(100)

    def browse(self,field):
        path,_=W.QFileDialog.getOpenFileName(self,"Choose profile",str(self.owner.root),"JSON (*.json)")
        if path:field.setText(path)

    def measure_clicked(self):
        if self.busy:return
        if not self.confirm.isChecked():self.status.setText("Confirm sensor/mounting, secure the sensor and stop the motor first.");return
        try:
            calibration=validate_calibration(load_json(self.cal.text()));mount=self.mount.text().strip()
            if not mount:raise ValueError("Enter mounting ID")
            SignalProcessor({"mode":"calibrated","calibration":calibration},self.owner.device)
        except Exception as e:self.status.setText(str(e));return
        box=W.QMessageBox.question(self,"Mounted stationary baseline","Sensor secured at measurement position and motor stopped? Capture 10 seconds now?")
        if box != W.QMessageBox.StandardButton.Yes:return
        self.cancel.clear()
        self.baseline.clear();self.owner.signal_profile=None;self.owner.refresh_signal_label();self.confirm.setChecked(False)
        device=dict(self.owner.device,port=self.owner.port.currentText());self.busy=True;self.apply.setEnabled(False);self.measure.setEnabled(False);self.status.setText("Measuring stationary XYZ… keep the mounting still. Previous active baseline invalidated.")
        def work():
            try:
                from .baseline_capture import capture_baseline
                path=capture_baseline(self.owner.root,device,calibration,mount,cancel=self.cancel);self.mailbox.put(("baseline",str(path)))
            except Exception as e:self.mailbox.put(("error",str(e)))
        threading.Thread(target=work,daemon=True).start()

    def apply_clicked(self):
        try:
            mode=("legacy","calibrated","vertical")[self.mode.currentIndex()]
            profile={"mode":mode,"axis":"xyz"[self.owner.axis.currentIndex()]}
            if mode!="legacy":
                if not self.confirm.isChecked():raise ValueError("Confirm this calibration belongs to the same sensor/mounting")
                profile["calibration"]=load_json(self.cal.text())
            if mode=="vertical":profile.update(baseline=load_json(self.baseline.text()),mounting_id=self.mount.text().strip(),mounting_confirmed=self.confirm.isChecked())
            SignalProcessor(profile,self.owner.device)
            write_json(self.owner.root/"settings/sensor_setup.json",{"calibration_path":self.cal.text(),"baseline_path":self.baseline.text(),"mounting_id":self.mount.text()})
            self.owner.signal_profile=profile;self.details.setPlainText(json.dumps(profile,indent=2));self.status.setText("Applied signal: "+self.mode.currentText()+". Snapshot will be saved with the next session.")
            self.owner.refresh_signal_label()
        except Exception as e:self.status.setText("Cannot apply: "+str(e))

    def poll(self):
        while not self.mailbox.empty():
            kind,value=self.mailbox.get();self.busy=False;self.apply.setEnabled(True);self.measure.setEnabled(True)
            if kind=="baseline":self.baseline.setText(value);self.details.setPlainText(json.dumps(load_json(value),indent=2));self.status.setText("Baseline passed. Select Vertical and Apply to use it.")
            else:self.status.setText("Baseline rejected: "+value)

    def reject(self):
        if self.busy:self.cancel.set();self.status.setText("Cancelling baseline… wait for serial owner to close.");return
        super().reject()

    def closeEvent(self,event):
        if self.busy:self.cancel.set();event.ignore()
        else:super().closeEvent(event)


class CompareDialog(W.QDialog):
    def __init__(self,owner):
        super().__init__(owner);self.owner=owner;self.setWindowTitle("Compare models — offline / Unvalidated");self.resize(1100,650);self.busy=False;self.cancel=threading.Event();self.mailbox=queue.Queue();self.path=None
        layout=W.QVBoxLayout(self);self.opt=W.QCheckBox("Enable Experimental comparison (Unvalidated)");layout.addWidget(self.opt)
        self.table=W.QTableWidget(0,7);self.table.setHorizontalHeaderLabels(["Window","Model / EXP","Class","Probabilities (manifest order)","Time ms","Status","Reason"]);self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.ResizeToContents);layout.addWidget(self.table)
        self.status=W.QLabel("Uses one saved signal/window session. Models load sequentially; Zhou may be slow on CPU.");self.status.setWordWrap(True);layout.addWidget(self.status)
        footer=W.QHBoxLayout();self.start=W.QPushButton("Compare models");self.export=W.QPushButton("Export comparison");self.export.setEnabled(False);stop=W.QPushButton("Stop / Close");footer.addWidget(self.start);footer.addWidget(self.export);footer.addWidget(stop);layout.addLayout(footer)
        self.start.clicked.connect(self.run);self.export.clicked.connect(self.export_clicked);stop.clicked.connect(self.reject)
        self.timer=QtCore.QTimer(self);self.timer.timeout.connect(self.poll);self.timer.start(100)

    def run(self):
        if not self.opt.isChecked():self.status.setText("Enable Experimental comparison explicitly.");return
        if not Path(self.owner.source_path).is_file():self.status.setText("Open a recording first.");return
        try:profile=self.owner.signal_for_new_session()
        except Exception as e:self.status.setText(str(e));return
        self.cancel.clear()
        self.owner.unload_model();self.busy=True;self.start.setEnabled(False);self.opt.setEnabled(False);self.table.setRowCount(0);self.status.setText("Preparing common offline signal/window session…")
        def work():
            try:
                from .compare import compare_recording
                path=compare_recording(self.owner.root,dict(self.owner.device,axis="xyz"[self.owner.axis.currentIndex()]),self.owner.feature,self.owner.source_path,profile,True,lambda r:self.mailbox.put(("row",r)),self.cancel)
                self.mailbox.put(("done",str(path)))
            except Exception as e:self.mailbox.put(("error",str(e)))
        threading.Thread(target=work,daemon=True).start()

    def poll(self):
        for _ in range(min(40,self.mailbox.qsize())):
            kind,v=self.mailbox.get()
            if kind=="row":
                if self.table.rowCount()>=500:self.table.removeRow(0)
                n=self.table.rowCount();self.table.insertRow(n);p=v.get("prediction",{});values=[v.get("window_id"),v["name"],p.get("class",""),json.dumps(p.get("probabilities",{})),v.get("processing_ms",""),v["status"],v.get("reason","")]
                for c,x in enumerate(values):self.table.setItem(n,c,W.QTableWidgetItem(str(x)))
                self.status.setText("Comparing "+v["name"]+"; table shows last 500 rows, all results saved.")
            else:
                self.busy=False;self.start.setEnabled(True);self.opt.setEnabled(True);self.opt.setChecked(False)
                if kind=="done":self.path=Path(v);self.export.setEnabled(True);self.status.setText("Comparison saved: "+v)
                else:self.status.setText("Comparison failed: "+v)

    def export_clicked(self):
        if not self.path:return
        filename,_=W.QFileDialog.getSaveFileName(self,"Export comparison",str(self.owner.root/(self.path.name+"_comparison.zip")),"ZIP (*.zip)")
        if filename:
            if Path(filename).resolve().is_relative_to(self.path.resolve()):self.status.setText("Export outside session folder");return
            import zipfile
            with zipfile.ZipFile(filename,"w",zipfile.ZIP_DEFLATED) as z:
                for file in self.path.iterdir():
                    if file.is_file():z.write(file,self.path.name+"/"+file.name)
            self.status.setText("Exported "+filename)

    def reject(self):
        if self.busy:self.cancel.set();self.status.setText("Stopping after current model/window…");return
        super().reject()

    def closeEvent(self,event):
        if self.busy:self.cancel.set();event.ignore()
        else:super().closeEvent(event)
