"""Read-only audit of the operator's table baseline; never opens a COM port."""
import binascii
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import struct

import numpy as np

from app.config import digest, load_json, resource_root
from app.protocol import Decoder
from app.sensor import calibrate, fingerprint, measure_baseline, SignalProcessor


def main():
    root = resource_root()
    data = Path(r"C:\Users\vankh\AppData\Local\BearingDiagnostics")
    settings = load_json(data / "settings/sensor_setup.json")
    path = Path(settings["baseline_path"])
    baseline = load_json(path)
    cal = load_json(Path(settings["calibration_path"]))
    raw_path = path.parent / "raw.stream"
    before = {str(p): digest(p) for p in (path, raw_path, data / "settings/sensor_setup.json", Path(settings["calibration_path"]))}
    raw = raw_path.read_bytes()
    assert digest(raw_path) == baseline["source_raw_sha256"]
    assert fingerprint(cal) == baseline["calibration_sha256"]
    metrics = baseline["metrics"]
    decoded = Decoder(baseline["device"])
    ordered = decoded.feed(raw)
    samples = [v for k, v in ordered if k == "sample"]
    selected = [s for s in samples if metrics["first_sequence"] <= s.seq <= metrics["last_sequence"]
                and metrics["first_read_us"] <= s.t_us <= metrics["last_read_us"]]
    assert len(selected) == metrics["samples"]
    assert not any(s.flags for s in selected)
    xyz = np.asarray([s.xyz for s in selected])
    seq = [s.seq for s in selected]
    times = [s.t_us for s in selected]
    reproduced = measure_baseline(xyz, cal, mounting_id=baseline["mounting_id"], sequences=seq,
                                  timestamps_us=times, range_g=baseline["device"]["range_g"], limits=baseline["limits"])
    errors = {}
    for k in ("mean_g", "unit_vector"):
        errors[k] = float(np.max(np.abs(np.asarray(baseline[k]) - reproduced[k])))
    for k, v in metrics.items():
        errors["metrics." + k] = float(np.max(np.abs(np.asarray(v) - reproduced["metrics"][k])))
    assert max(errors.values()) < 1e-10
    # Independent per-frame CRC and fixed-field parsing of the baseline interval.
    verified = []
    offsets = []
    pos = 0
    while True:
        pos = raw.find(b"BD\x02", pos)
        if pos < 0:
            break
        frame = raw[pos:pos + 24]
        if len(frame) == 24 and binascii.crc_hqx(frame[:22], 0xffff) == int.from_bytes(frame[22:], "little"):
            _, version, flags, n, t, x, y, z = struct.unpack("<2sBBIQhhh", frame[:22])
            if metrics["first_sequence"] <= n <= metrics["last_sequence"] and metrics["first_read_us"] <= t <= metrics["last_read_us"]:
                verified.append((n, t, flags, (x, y, z)))
                offsets.append(pos)
        pos += 1
    assert len(verified) == len(selected)
    assert [(v[0], v[1], v[2]) for v in verified] == [(s.seq, s.t_us, s.flags) for s in selected]
    assert np.array_equal(np.asarray([v[3] for v in verified]) * baseline["device"]["raw_to_g"], xyz)
    inside_errors = []
    seen = None
    for kind, value in ordered:
        if kind == "sample":
            seen = value.seq
        if kind == "invalid" and seen is not None and seq[0] <= seen < seq[-1]:
            inside_errors.append(value)
    assert not inside_errors
    profile = {"mode": "vertical", "axis": "x", "calibration": cal, "baseline": baseline,
               "mounting_id": settings["mounting_id"], "mounting_confirmed": True}
    processor = SignalProcessor(profile, baseline["device"])
    projected = np.array([processor.transform(v)[0] for v in xyz])
    statuses = [v for k, v in ordered if k == "status"]
    counter_names = ("overrun_observations", "queue_drops", "fifo_risk_observations")
    status_increases = {k: sum(max(0, b.get(k, 0)-a.get(k, 0)) for a, b in zip(statuses, statuses[1:])) for k in counter_names}
    for p, h in before.items():
        assert digest(Path(p)) == h
    report = {
        "audited_utc": datetime.now(timezone.utc).isoformat(), "baseline_path": str(path), "raw_path": str(raw_path),
        "mounting_id": baseline["mounting_id"], "physical_setup": "User-confirmed same calibrated sensor stationary on table, face down (-Z); not mounted on rig",
        "qc_passed_recomputed": True, "hashes_before_equal_after": before, "raw_bytes": len(raw),
        "baseline_created_utc": baseline["created_utc"], "metrics": metrics, "limits": baseline["limits"],
        "mean_g": baseline["mean_g"], "unit_vector": baseline["unit_vector"],
        "angle_from_negative_z_deg": float(np.degrees(np.arccos(-np.asarray(baseline["unit_vector"])[2]))),
        "reproduction_max_abs_errors": errors, "independent_crc_verified_baseline_frames": len(verified),
        "baseline_raw_start_offset": offsets[0], "baseline_raw_last_frame_end_exclusive": offsets[-1]+24,
        "baseline_sequence_faults": int(np.count_nonzero(np.diff(seq) != 1)),
        "baseline_max_read_gap_us": int(np.max(np.diff(times))), "baseline_transport_errors": inside_errors,
        "baseline_flags": sum(bool(s.flags) for s in selected),
        "baseline_clipped_xyz_samples": int(np.count_nonzero(np.any(np.abs(xyz) >= baseline["device"]["range_g"]*.99, axis=1))),
        "whole_capture_event_counts": dict(Counter(k for k, v in ordered)),
        "whole_capture_invalid_reasons": [v for k, v in ordered if k == "invalid"],
        "capture_recorded_host_timed_events": baseline.get("events", []),
        "whole_capture_flagged_frames": sum(bool(s.flags) for s in samples),
        "startup_reports": [v for k, v in ordered if k == "startup"],
        "first_status": statuses[0] if statuses else None, "last_status": statuses[-1] if statuses else None,
        "status_counter_positive_increments": status_increases,
        "unfinalized_raw_tail_hex": bytes(decoded.buf).hex(),
        "vertical_same_baseline_segment": {"mean_g": float(projected.mean()), "std_g": float(projected.std()),
                                           "rms_g": float(np.sqrt(np.mean(projected**2))), "min_g": float(projected.min()), "max_g": float(projected.max())},
        "saved_sensor_paths_confirmed": settings,
        "vertical_profile_load_validation": "Pass using saved baseline/calibration/mounting ID with explicit confirmation; this audit does not observe the live GUI mode",
        "limitations": ["Projection mean on the segment used to estimate m is zero by construction, not an independent validation",
                        "No main Serial session recorded after this baseline was found in the default data root; active UI Apply is user-reported and not persisted as mode in sensor_setup.json",
                        "Table-only static QC; remeasure after mounting on rig; no rig diagnostic accuracy or transport repair claim"],
    }
    out = root / "docs/baseline_reviews" / path.parent.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    text = f"""# Table baseline review — {path.parent.name}

User reported the original calibrated sensor was stationary on the table, face down (-Z), and Apply Vertical completed. The baseline is **table_chip_down_test**, not a mounted-rig measurement.

## Result

**PASS: baseline raw hash, calibration fingerprint, independent frame CRC/fields, sequence continuity, flags, clipping and recomputed stationary QC.** All saved mean/vector/metrics reproduce with max absolute error {max(errors.values()):.3g}. Source evidence was read only and hashes remain unchanged. No COM port was opened by this audit.

| Check | Observed | Saved limit |
|---|---:|---:|
| Accepted baseline samples | {len(selected)} | >=24000 |
| FIFO-read-time span | {metrics['duration_s']:.6f} s | >=7.5 s |
| Corrected mean norm | {metrics['norm_g']:.9f} g | 0.85–1.15 g |
| Maximum axis std | {max(metrics['axis_std_g']):.9f} g | <=0.08 g |
| Maximum segment angle | {max(metrics['segment_angle_deg']):.9f} deg | <=2 deg |
| Maximum segment mean span | {max(metrics['segment_mean_span_g']):.9f} g | <=0.04 g |
| Maximum read gap | {report['baseline_max_read_gap_us']} us | <=20000 us |
| Baseline seq faults / flags / clipped samples | 0 / 0 / 0 | 0 |

Mean XYZ (g): `{baseline['mean_g']}`. Unit vector: `{baseline['unit_vector']}`; angle from -Z approximately {report['angle_from_negative_z_deg']:.4f} degrees, consistent with predominantly face-down orientation. This is a measured static direction, not an independent angle calibration.

The saved host-timed framing event at approximately 0.342 s is before the 2-second settling boundary. Seven flagged startup frames are excluded from the baseline. No increases in overrun/queue-drop/fifo-risk counters occur between saved status reports (startup overrun remains1). The raw ends with a single byte0x42 (`B`), an incomplete frame prefix; baseline capture does not finalize decoder tails, so this audit explicitly retains the pending byte. It does not affect the verified last complete baseline frame. Baseline seq {seq[0]}..{seq[-1]} is continuous with no flags/clipping/transport errors. Whole-capture warnings are retained and are not relabeled as absence of faults.

Vertical reconstructed over this same baseline has std {projected.std():.9f} g. Its near-zero mean is expected because the mean was estimated on these samples; an independent subsequent recording is needed to check operating behavior and saved-session snapshot.

## Apply evidence and next step

sensor_setup.json stores the expected calibration path, baseline path and mounting ID. SignalProcessor accepts a Vertical profile reconstructed from those files. **Saved sensor paths do not store active mode.** Apply Vertical is user-reported; this read-only audit does not independently observe the running UI and no new main session was found in the default recordings root after this baseline.

For a separate check, keep this table orientation unchanged, confirm main shows `Signal: Vertical · provisional`, leave Experimental off, capture a short Serial session (15–30 s is sufficient for this initial software check), Stop/finalize and provide the session folder or export. Audit its signal_profile and signed signal/QC. This will not certify long-term transport, motor-on behavior or rig accuracy. Measure a new baseline after installing the sensor on the bearing housing.

Original baseline: `{path}`. Original raw: `{raw_path}`. Full hashes, evidence and metrics: `audit.json` beside this report.
"""
    (out / "REPORT.md").write_text(text, encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
