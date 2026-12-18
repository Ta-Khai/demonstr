from __future__ import annotations
from collections import Counter, deque
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import platform
import queue
import threading
import time
import uuid
from copy import deepcopy
import numpy as np
import psutil
import serial
import torch
from .config import config_hash, digest, load_json, resource_root, validate_device, validate_feature
from .features import Features, model_input
from .protocol import Clock, Decoder
from .windowing import Windows
from .sensor import SignalProcessor
from .rig_features import signed_z, xyz_features, FEATURE_NAMES
from .rig_qc import RigGate
from . import __version__


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class Session:
    """Acquisition/disk writer independent of bounded feature worker and UI polling.

    Offline blocks at the feature queue; live/replay drops NEW windows on a full
    queue, preserving raw bytes. Stop drains all accepted complete windows.
    """
    def __init__(self, root, device, feature, source, mode="offline", model=None,
                 experimental=False, specimen=None, queue_size=8, config_sources=None, signal_profile=None):
        self.root = Path(root)
        self.rig_backend = bool(model and getattr(model, "backend_type", None) == "rig_extra_trees_v1")
        if self.rig_backend:
            signal_profile = deepcopy(signal_profile)
            if not signal_profile or signal_profile.get("mode") not in ("vertical", "script_signed_z"):
                raise ValueError("Rig Extra Trees requires a passing same-mount signed-Z baseline")
            signal_profile["mode"] = "vertical"
            if device["protocol"] != "bd_binary_v2":
                raise ValueError("Rig Extra Trees requires the verified binary XYZ device profile")
        self.signal = SignalProcessor(signal_profile, device)
        if self.rig_backend:
            signed_z(self.signal.mean, self.signal.baseline)
        self.device = validate_device(dict(device))
        self.feature = validate_feature(dict(feature))
        if mode not in ("offline", "replay", "serial"):
            raise ValueError("Unknown acquisition mode")
        if model and config_hash(model.features) != config_hash(feature):
            raise ValueError("Feature config must match selected manifest")
        self.model, self.experimental = model, experimental
        self.requested_source = str(source)
        if self.rig_backend and mode != "serial" and Path(source).suffix.lower() == ".mat":
            raise ValueError("Rig Extra Trees requires simultaneous XYZ; a single-axis MAT recording is unsupported")
        if self.rig_backend and mode != "serial" and Path(source).suffix.lower() == ".csv":
            import csv
            with Path(source).open(newline="", encoding="utf-8-sig") as stream:
                columns = next(csv.reader(stream), [])
            expected = ["sample","t_us","seq","nominal_x_g","nominal_y_g","nominal_z_g",
                        "corrected_x_g","corrected_y_g","corrected_z_g","selected_g","clipped_xyz",
                        "range_x","range_y","range_z","impossible_raw_code_or_nonfinite",
                        "xy_range_warning","z_calibrated_g","z_signed_residual_g"]
            if columns != expected:
                raise ValueError("Rig Extra Trees needs the exact 18-column signed-Z schema")
            raw_source = Path(source).with_name("raw.stream")
            if not raw_source.is_file():
                raise ValueError("Rig Extra Trees CSV replay requires its sibling raw.stream for transport/status QC")
            source = raw_source
        self.source, self.mode = str(source), mode
        self.known_stop_tail = False
        if self.rig_backend and mode != "serial":
            prior_session = Path(self.source).with_name("session.json")
            if prior_session.is_file():
                saved = load_json(prior_session)
                self.known_stop_tail = (saved.get("raw_sha256") == digest(Path(self.source)) and
                                        saved.get("summary", {}).get("input_end_reason") == "stop")
        self.id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
        self.path = self.root / "recordings" / self.id
        self.path.mkdir(parents=True)
        self.lock = threading.RLock()
        self.file_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.input_done = threading.Event()
        self.queue = queue.Queue(maxsize=queue_size)
        self.done = threading.Event()
        self.raw_view = deque(maxlen=30000)
        self.history = deque(maxlen=250)
        self.latest = None
        self.counts = Counter()
        self.votes = Counter()
        self.metrics = {k: deque(maxlen=10000) for k in ("feature_ms", "preview_ms", "rig_feature_ms", "inference_ms", "qc_wait_ms", "queue_ms", "processing_ms", "end_to_end_ms", "rss_mb")}
        self.state, self.error = "Collecting", None
        self.disconnected = False
        self.last_data_at = None
        self.input_end_reason = None
        self.startup_verified = False
        self.startup_recovered = False
        self.pending_startup_framing = 0
        self.startup_next_seq = 0
        self.previous_device_status = None
        self.started = time.perf_counter()
        self.last_result_at = None
        self.qc = Clock(device)
        self.windows = Windows(feature["window"], feature["stride"], 0 if self.rig_backend else "xyz".index(device["axis"]), None if self.rig_backend else device.get("range_g"))
        self.rig_gate = RigGate() if self.rig_backend else None
        self.meta = {"schema_version": 1, "id": self.id, "started_utc": utcnow(), "mode": mode,
                     "config_sources": deepcopy(config_sources),
                     "source": self.source, "requested_source": self.requested_source, "device": device, "feature_config": feature,
                     "config_sha256": config_hash({"device": device, "feature": feature}),
                     "model": model.snapshot if model else None, "experimental_enabled": experimental,
                     "specimen": specimen or {}, "source_sha256": None,
                     "policies": {"stop": "drain accepted complete windows; no padding",
                                  "overload": "offline blocks; live/replay skips new windows; raw retained if disk succeeds",
                                  "aggregation": "majority vote of predicted valid windows; ties reported; not ground truth",
                                  "rate": "serial record cadence; sensor new sample rate remains unverified",
                                  "boundaries": "invalid/startup/gap/reset/duplicate/device error/sequence gap; never bridge"},
                     "machine": {"platform": platform.platform(), "cpu": platform.processor(),
                                 "cpu_count": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total/2**30, 2),
                                 "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                                 "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
        build_info = resource_root()/"build-info.json"
        self.meta["application"] = load_json(build_info) if build_info.exists() else {
            "app_version": __version__, "application_sha256": {
                str(p.relative_to(resource_root())): digest(p) for p in (resource_root()/"app").rglob("*.py")}}
        write_json(self.path / "session.json", self.meta)
        self.results = (self.path / "windows.jsonl").open("w", encoding="utf-8")
        self.events = (self.path / "events.jsonl").open("w", encoding="utf-8")
        self.meta["signal_profile"] = deepcopy(self.signal.profile)
        self.meta["signal_units"] = {"decoder":"nominal_g (raw counts scaled once)","calibration":"offset/gain applied once to nominal_g", "selected":"signed calibrated Z residual g" if self.rig_backend else "signed vertical residual g" if self.signal.mode=="vertical" else "axis g"}
        if self.rig_backend:
            self.meta["rig_input"] = {"feature_names": list(FEATURE_NAMES), "model_input": "calibrated XYZ statistics", "preview_only": "signed Z GASF/GADF/CWT", "confirmation": "1023 following samples plus next device status; unknown tail is not confirmed", "baseline_sha256": config_hash(self.signal.baseline), "calibration_sha256": config_hash(self.signal.calibration)}
        write_json(self.path/"session.json",self.meta)
        self.signals = (self.path/"signals.csv").open("w",encoding="utf-8")
        header="sample,t_us,seq,nominal_x_g,nominal_y_g,nominal_z_g,corrected_x_g,corrected_y_g,corrected_z_g,selected_g,clipped_xyz"
        if self.rig_backend:
            header+=",range_x,range_y,range_z,impossible_raw_code_or_nonfinite,xy_range_warning,z_calibrated_g,z_signed_residual_g"
        self.signals.write(header+"\n")

    def start(self):
        self.processor = threading.Thread(target=self._process, name="features", daemon=True)
        self.capture = threading.Thread(target=self._capture, name="acquisition", daemon=True)
        self.processor.start()
        self.capture.start()
        return self

    def stop(self):
        with self.lock:
            if self.done.is_set():
                return
            self.stop_event.set()
            self.state = "Stopping"

    def event(self, kind, detail):
        with self.file_lock:
            self.events.write(json.dumps({"utc": utcnow(), "kind": kind, "detail": detail,
                                          "after_sample": self.windows.total}) + "\n")
            self.events.flush()

    def _boundary(self, reason):
        if self.rig_gate and self.windows.total:
            self.rig_gate.fault(self.windows.total, reason)
        closed = self.windows.boundary()
        with self.lock:
            self.raw_view.clear()
            self.state = "Stopping" if self.stop_event.is_set() else "Collecting"
            if self.latest:
                self.latest["stale"] = True
        self.event("boundary", {"reason": reason, "closed_segment": closed})

    def _record(self, row):
        with self.file_lock:
            self.results.write(json.dumps(row, allow_nan=False)+"\n")
            self.results.flush()
        with self.lock:
            self.history.append(row)
            self.counts[row["status"]] += 1
            if row.get("prediction"):
                self.votes[row["prediction"]["class"]] += 1

    def _queue_rig_items(self, items):
        for item in items:
            w = item["window"]
            w.xy_warning = item["xy_warning"]
            if item["reasons"]:
                row = self._window_row(w)
                row.update(status="skipped", reason="; ".join(dict.fromkeys(item["reasons"])), qc_confirmation="rejected")
                self._record(row)
                continue
            w.qc_confirmed_at = time.perf_counter()
            w.qc_wait_ms = (w.qc_confirmed_at-item["enqueued_at"])*1000
            queued = (w, item["enqueued_at"])
            if self.mode == "offline":
                self.queue.put(queued)
            else:
                try:
                    self.queue.put_nowait(queued)
                except queue.Full:
                    row = self._window_row(w)
                    row.update(status="skipped", reason="Feature queue full; raw retained", qc_confirmation="confirmed_qc")
                    self._record(row)
                    self.event("backlog", {"window_id": w.id})

    def _consume(self, events):
        for kind, value in events:
            with self.lock:
                self.counts[kind] += 1
            if kind != "sample":
                self.event(kind, value)
                if kind == "invalid" and value == "Binary framing loss" and self.counts["sample"] == 0 and not self.startup_verified:
                    self.pending_startup_framing += 1
                if kind == "status":
                    self.meta["last_device_status"] = value
                    if self.rig_gate:
                        self.rig_gate.status(self.windows.total, value)
                    changed = self._device_status_qc(value)
                    if changed and self.rig_gate:
                        self._boundary("status_counter_change")
                    if self.rig_gate:
                        self._queue_rig_items(self.rig_gate.ready(self.windows.total))
                if kind in ("invalid", "startup"):
                    self._boundary(kind)
                if kind == "startup" and isinstance(value, dict):
                    reports = self.meta.setdefault("device_reports", [])
                    reports.append(value)
                    del reports[:-32]
                    if value.get("ok") is not True or value.get("scale_g") != self.device["raw_to_g"] or value.get("odr_hz") != self.device["declared_odr_hz"]:
                        raise ValueError("Device startup report does not match selected profile")
                    if self.counts["sample"] == 0:
                        self.startup_verified = True
                        self.counts["startup_framing_recovery"] += self.pending_startup_framing
                        self.pending_startup_framing = 0
                continue
            t, clock_event = self.qc.accept(value)
            if clock_event:
                with self.lock:
                    self.counts[clock_event] += 1
                self.event(clock_event, {"t_us": value.t_us, "seq": value.seq, "flags": value.flags})
                if clock_event != "wrap":
                    self._boundary(clock_event)
            if value.flags:
                if self.startup_verified and self.windows.total == 0 and value.seq == self.startup_next_seq:
                    self.counts["startup_flag_frames"] += 1
                    self.startup_next_seq += 1
                # Raw bytes retained, sensor-error samples excluded from features.
                if self.rig_gate:
                    self._boundary("firmware_flags")
                continue
            self.last_data_at = time.perf_counter()
            nominal = np.asarray(value.xyz, dtype=np.float64)
            impossible = bool(not np.isfinite(nominal).all() or np.any(np.rint(nominal/self.device["raw_to_g"]) < -4096) or np.any(np.rint(nominal/self.device["raw_to_g"]) > 4095)) if self.rig_backend else False
            selected, corrected, clipped = self.signal.transform(value.xyz)
            ranges = np.abs(nominal) >= .99*self.device["range_g"] if self.rig_backend else None
            if self.rig_backend:
                selected = signed_z(corrected, self.signal.baseline)
                values = [self.windows.total+1,t,value.seq,*nominal,*corrected,selected,int(ranges.any()),
                          *map(int,ranges),int(impossible),int(ranges[:2].any()),corrected[2],selected]
            else:
                values = [self.windows.total+1,t,value.seq,*value.xyz,*corrected,selected,int(clipped)]
            self.signals.write(",".join(map(str,values))+"\n")
            if self.rig_backend and (impossible or ranges[2]):
                self.windows.total += 1
                self._boundary("impossible_raw_code_or_nonfinite" if impossible else "Z_near_range")
                continue
            processed = [selected, 0, 0] if self.rig_backend else list(value.xyz)
            if not self.rig_backend:
                processed["xyz".index(self.device["axis"])] = selected
            with self.lock:
                self.raw_view.append((t/1e6, selected))
            w = self.windows.add(t, processed, False if self.rig_backend else clipped,
                                 nominal=nominal if self.rig_backend else None,
                                 corrected=corrected if self.rig_backend else None,
                                 seq=value.seq if self.rig_backend else None,
                                 range_flags=ranges if self.rig_backend else None)
            if self.rig_gate and ranges[:2].any():
                self.rig_gate.xy_warning(self.windows.total)
            if w:
                item = (w, time.perf_counter())
                if self.rig_gate:
                    evicted = self.rig_gate.offer(*item)
                    if evicted:
                        self._queue_rig_items([evicted])
                elif self.mode == "offline":
                    self.queue.put(item)
                else:
                    try:
                        self.queue.put_nowait(item)
                    except queue.Full:
                        row = self._window_row(w)
                        row.update(status="skipped", reason="Feature queue full; raw retained")
                        self._record(row)
                        self.event("backlog", {"window_id": w.id})
            if self.rig_gate:
                self._queue_rig_items(self.rig_gate.ready(self.windows.total))

    def _device_status_qc(self, report):
        previous = self.previous_device_status
        changed = False
        if previous is not None:
            for key, counter in (("overrun_observations", "status_overrun_increases"), ("queue_drops", "status_queue_drop_increases")):
                now, before = report.get(key), previous.get(key)
                if type(now) is int and type(before) is int and now > before:
                    changed = True
                    self.counts[counter] += now-before
                    self.event("device_counter_increase", {"counter": key, "previous": before, "current": now})
                elif type(now) is int and type(before) is int and now < before:
                    changed = True
                    self.counts["status_counter_resets"] += 1
            if report.get("fifo_risk_observations") != previous.get("fifo_risk_observations"):
                changed = True
                self.counts["status_fifo_risk_changes"] += 1
        elif report.get("overrun_observations", 0) and not self.counts["startup_flag_frames"]:
            self.counts["device_overrun_history"] += 1
        self.previous_device_status = report
        return changed

    def qc_context(self):
        c = self.counts
        return {"startup_verified": self.startup_verified, "startup_recovered": self.startup_recovered,
                "startup_framing_recovery": c["startup_framing_recovery"], "startup_flag_frames": c["startup_flag_frames"],
                "stream_invalid": max(0, c["invalid"]-c["startup_framing_recovery"]-c["stop_truncated_tail"]),
                "stream_flag_frames": max(0, c["device_error_flags"]-c["startup_flag_frames"]),
                "stop_tail": self.meta.get("decoder_final_tail"),
                "limits": "Flagged frames and overrun observations do not specify an exact number of lost sensor samples."}

    def _capture(self):
        decoder = Decoder(self.device)
        transport_operation = True
        try:
            source = serial.Serial(self.source, self.device["baud"], timeout=0.2) if self.mode == "serial" else Path(self.source).open("rb")
            transport_operation = False
            with source, (self.path / "raw.stream").open("wb") as raw:
                last_data = time.perf_counter()
                replay_deadline = time.perf_counter()
                while not self.stop_event.is_set():
                    transport_operation = True
                    data = source.read(max(1, min(source.in_waiting, 8192))) if self.mode == "serial" else source.read(4096)
                    transport_operation = False
                    if not data:
                        if self.mode != "serial":
                            self.input_end_reason = "eof"
                            break
                        if time.perf_counter()-last_data > self.device["timeout_s"]:
                            transport_operation = True
                            raise TimeoutError("Serial timeout / disconnected: no data received")
                        continue
                    last_data = time.perf_counter()
                    raw.write(data)
                    raw.flush()
                    decoded = decoder.feed(data)
                    self._consume(decoded)
                    if self.mode == "replay":
                        stamps = [v.t_us for k, v in decoded if k == "sample"]
                        # Pace within each file chunk; gaps are segmented, never interpolated.
                        duration = sum(max(0, b-a) for a, b in zip(stamps, stamps[1:]) if 0 < b-a <= self.device["gap_us"])/1e6
                        replay_deadline += duration
                        self.stop_event.wait(max(0, replay_deadline-time.perf_counter()))
                final_events = decoder.feed(b"", final=True)
                self.meta["decoder_final_tail"] = decoder.final_tail
                if self.stop_event.is_set() or self.known_stop_tail:
                    # Keep the original invalid/QC event and raw bytes. Identify the
                    # expected partial transport tail separately from actionable faults.
                    self.counts["stop_truncated_tail"] += int(decoder.final_tail is not None)
                self._consume(final_events)
            if self.mode != "serial":
                self.meta["source_sha256"] = digest(Path(self.source))
            if self.counts["sample"] == 0 and not self.stop_event.is_set():
                raise ValueError("No valid samples: check baud, protocol and file format")
        except Exception as e:
            logging.exception("Acquisition failed")
            self.error = str(e)
            self.disconnected = self.mode == "serial" and transport_operation and isinstance(e, OSError)
            self.input_end_reason = "disconnected" if self.disconnected else "error"
            try:
                self.event("capture_error", self.error)
            except OSError:
                pass
        finally:
            if self.input_end_reason is None:
                self.input_end_reason = "stop" if self.stop_event.is_set() else "error"
            if self.rig_gate:
                self._queue_rig_items(self.rig_gate.finish())
            closed = self.windows.boundary()
            try:
                self.event("input_finished", {"closed_segment": closed})
            except OSError:
                pass
            self.input_done.set()
            self.queue.put(None)

    @staticmethod
    def _window_row(w):
        row = {"window_id": w.id, "segment": w.segment, "start_sample": w.start_sample,
                "end_sample": w.end_sample, "t0_us": w.t0_us, "t1_us": w.t1_us,
                "quality": {"clipped": w.clipped, "constant": bool(np.ptp(w.raw) == 0)}}
        if w.nominal_xyz is not None:
            row["source_start_row0"] = w.start_sample-1
            row["source_stop_row0_exclusive"] = w.end_sample
            row["quality"].update(xy_range_warning=bool(getattr(w, "xy_warning", False)),
                                  range_x=bool(w.range_flags[:,0].any()),
                                  range_y=bool(w.range_flags[:,1].any()), range_z=bool(w.range_flags[:,2].any()))
        return row

    def _process(self):
        try:
            extractor = Features(self.feature)
            while True:
                item = self.queue.get()
                if item is None:
                    break
                w, enqueued = item
                begin = time.perf_counter()
                row = self._window_row(w)
                row["queue_ms"] = (begin-getattr(w,"qc_confirmed_at",enqueued))*1000
                if self.rig_backend:
                    row["qc_wait_ms"] = w.qc_wait_ms
                try:
                    with self.lock:
                        self.state = "Stopping" if self.stop_event.is_set() else "Processing"
                    tensor = extractor(w.raw)
                    preview_done = time.perf_counter()
                    if self.rig_backend:
                        row["preview_ms"] = (preview_done-begin)*1000
                    invalid = w.clipped or row["quality"]["constant"]
                    if self.rig_backend:
                        features_started = time.perf_counter()
                        vector = xyz_features(w.corrected_xyz, w.nominal_xyz)
                        row["rig_feature_ms"] = (time.perf_counter()-features_started)*1000
                        row["feature_names"] = list(FEATURE_NAMES)
                        row["features"] = vector.tolist()
                        row["qc_confirmation"] = "confirmed_qc"
                        row["preview_signal"] = "signed calibrated Z residual; images are not model input"
                    row["feature_ms"] = (time.perf_counter()-begin)*1000
                    if not invalid and self.startup_verified:
                        self.startup_recovered = True
                    row["status"] = "invalid_window" if invalid else "features_only"
                    if invalid:
                        row["reason"] = "Clipped or constant input; inference blocked"
                    elif self.model and self.experimental:
                        pred_start = time.perf_counter()
                        row["prediction"] = self.model.predict(vector if self.rig_backend else model_input(tensor, self.feature, w.raw))
                        row["inference_ms"] = (time.perf_counter()-pred_start)*1000
                        row["status"] = "predicted"
                    else:
                        row["reason"] = "No checkpoint" if not self.model else "Experimental inference disabled"
                    row["processing_ms"] = (time.perf_counter()-begin)*1000
                    row["end_to_end_ms"] = (time.perf_counter()-enqueued)*1000
                    row["completed_utc"] = utcnow()
                    self._record(row)
                    with self.lock:
                        # All three images, raw window and prediction change atomically.
                        self.latest = {"row": row, "tensor": tensor, "raw": w.raw,
                                       "updated_at": time.perf_counter(), "stale": bool(self.error) or (w.segment != self.windows.segment and not self.input_done.is_set())}
                        self.last_result_at = time.perf_counter()
                        self.state = "Stopping" if self.stop_event.is_set() else ("Processing" if self.input_done.is_set() else "Collecting")
                        for key in self.metrics:
                            if key in row:
                                self.metrics[key].append(row[key])
                        self.metrics["rss_mb"].append(psutil.Process().memory_info().rss/2**20)
                except Exception as e:
                    row.update(status="failed", reason=str(e))
                    self._record(row)
                    self.event("window_failed", {"window_id": w.id, "error": str(e)})
                    with self.lock:
                        if self.latest:
                            self.latest["stale"] = True
        except Exception as e:
            self.error = str(e)
            self.stop_event.set()
            # Keep draining so acquisition cannot deadlock while finalizing.
            while self.queue.get() is not None:
                pass
        finally:
            try:
                self._finish()
            except Exception as e:
                self.error = f"Session finalization failed: {e}"
                logging.exception(self.error)
            with self.lock:
                self.state = self.completion_state()
                if self.latest and self.error:
                    self.latest["stale"] = True
            self.done.set()

    def completion_state(self):
        if self.error:
            return "Disconnected" if self.disconnected else "Error"
        return "Stopped" if self.stop_event.is_set() else "Completed"

    def _finish(self):
        self.signals.close()
        self.results.close()
        self.events.close()
        elapsed = time.perf_counter()-self.started
        summary = {"counts": dict(self.counts), "prediction_counts": dict(self.votes),
                   "completion_state": self.completion_state(), "input_end_reason": self.input_end_reason,
                   "qc_context": self.qc_context(),
                   "prediction_ratios": {k: v/sum(self.votes.values()) for k, v in self.votes.items()},
                   "majority_vote": [k for k, v in self.votes.items() if v == max(self.votes.values())] if self.votes else [],
                   "aggregation": "majority vote of predicted valid windows; ties retained; not ground truth",
                   "tails": list(self.windows.tails), "tails_scope": "last 1000 nonempty segments; all boundaries in events.jsonl",
                   "uncovered_tail_samples_total": self.windows.tail_total, "elapsed_s": elapsed, "error": self.error,
                   "records_per_wall_second": self.counts["sample"]/elapsed,
                   "metrics_scope": "last up to 10000 successfully processed windows; host processing only; sensor-to-host latency unknown",
                   "metrics": {k: {"n": len(v), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))} for k, v in self.metrics.items() if v}}
        raw_path = self.path / "raw.stream"
        self.meta.update(finished_utc=utcnow(), summary=summary,
                         raw_sha256=digest(raw_path) if raw_path.exists() else None)
        write_json(self.path / "session.json", self.meta)

    def snapshot(self):
        with self.lock:
            return {"state": self.state, "error": self.error, "counts": dict(self.counts),
                    "disconnected": self.disconnected, "last_data_at": self.last_data_at,
                    "qc_context": self.qc_context(),
                    "latest": self.latest, "raw": list(self.raw_view), "history": list(self.history),
                    "queue_size": self.queue.qsize(),
                    "queue_age_s": self._queue_age(), "done": self.done.is_set()}

    def _queue_age(self):
        with self.queue.mutex:
            q = self.queue.queue
            return max(0, time.perf_counter()-q[0][1]) if q and q[0] else 0
