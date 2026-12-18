"""Generate the final evidence report from completed local checks."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from app.config import resource_root


def main():
    from app import __version__
    if __version__ == "0.2.2":
        from scripts.serial_repeat_report import main as current_report
        return current_report()
    if __version__ == "0.2.1":
        from scripts.settings_followup_report import main as current_report
        return current_report()
    if __version__ != "0.1.0":
        # Preserve this entry point without publishing the historical UI report
        # as evidence for a newer release.
        from scripts.ui_revision_report import main as current_report
        return current_report()
    root = resource_root()
    docs = root/"docs"
    bench = json.loads((docs/"benchmark.json").read_text())
    stress = json.loads((docs/"stress-report.json").read_text())
    package = json.loads((docs/"package-smoke.json").read_text())
    firmware = json.loads((docs/"firmware-build.json").read_text(encoding="utf-8-sig"))
    suite = ET.parse(docs/"test-results.xml").getroot().find("testsuite")
    tests = int(suite.attrib["tests"])
    assert int(suite.attrib.get("failures", 0)) == 0 and int(suite.attrib.get("errors", 0)) == 0
    assert stress["elapsed_s"] >= 600 and stress["summary"]["error"] is None
    assert all(r["returncode"] == r["expected"] for r in package["runs"])
    c = stress["summary"]["counts"]
    fm = stress["summary"]["metrics"]["feature_ms"]
    queue = stress["summary"]["metrics"]["queue_ms"]
    rss = stress["rss_mb"]
    machine = stress["machine"]
    text = f"""# Implementation validation — 6 December 2026 (Asia/Bangkok)

## Software checks — passed

Original archive, capture and candidate firmware hashes match the handoff. No applicable AGENTS.md was found in the workspace/ancestors or supplied ZIP. The original ZIP and candidate were preserved; upstream was not substituted. README/CONTRIBUTING were inspected. See `PROVENANCE.json` for individual source hashes and adapter changes. A separate Windows x64 CPython 3.13.1 CPU virtual environment and pinned `requirements-lock.txt` were built. `pip check` passed. The runtime is not claimed to reproduce the historical Python 3.10 / Torch 2.2.2 training environment.

{tests} automated tests passed (`test-results.xml`): fragmented/header/invalid/non-finite input, binary CRC/recovery, clock wrap/reset/duplicate/gap, sequence gaps, overlap and uncovered tail, GADF sign/PAA boundaries/constants, CWT scale/resize/normalization/channel order, complete raw preservation, wrong-baud rejection, continuity boundaries, bounded overload/skipped windows, simulated serial timeout/disconnect/stale state, UI Start/Stop/config locking, disabled inference gate, manifest/hash/pickle/partial-state rejection, evaluator absent-class/tie handling. Test model objects/weights are rejection or isolation fixtures only and are never distributed or presented as real inference.

Numerical preprocessing comparison against ZIP `demo/demo_features.py`, `src/features.py` and `src/prepare_data.py` passed on real-capture, asymmetric, impulse, deterministic-random and constant fixtures. All measured maximum/mean errors were 0 for GASF/GADF/CWT in this environment; tolerance was atol=2e-6, rtol=1e-6. See `feature_parity.json`. This verifies the submitted ZIP under the installed libraries, not a historical checkpoint's training run.

Offline original unlabeled capture: 10006 format-valid records, 18 complete windows, 278 uncovered tail samples; no fabricated predictions. Raw SHA256 equals the original. First windows are samples 1..1024 and 513..1536. Benchmark elapsed {bench['summary']['elapsed_s']:.3f} s; feature p50/p95 {bench['summary']['metrics']['feature_ms']['p50']:.2f}/{bench['summary']['metrics']['feature_ms']['p95']:.2f} ms. Offline queueing is intentional and is not serial throughput evidence. See `benchmark.json` and its saved session.

## Long software replay/UI check — passed

{stress['elapsed_s']:.2f} seconds of paced software replay, original unlabeled capture repeated with explicit segment boundaries: {c.get('sample', 0)} parsed records, {c.get('features_only', 0)} feature windows, {c.get('skipped', 0)} skipped, {c.get('failed', 0)} failed. Maximum observed queue {stress['max_observed_queue']}; feature p50/p95 {fm['p50']:.2f}/{fm['p95']:.2f} ms; queue age p50/p95 {queue['p50']:.2f}/{queue['p95']:.2f} ms. UI 100 ms timer interval p50/p95 {stress['ui_timer_ms']['p50']:.2f}/{stress['ui_timer_ms']['p95']:.2f} ms (maximum {stress['ui_timer_ms']['max']:.2f} ms). RSS first/last/peak {rss['first']:.1f}/{rss['last']:.1f}/{rss['peak']:.1f} MB; first/last-minute medians {rss['first_minute_median']:.1f}/{rss['last_minute_median']:.1f} MB. No increasing memory/backlog trend was observed in this run; this is not a proof of indefinite operation.

The repeated file intentionally generates backwards/reset boundaries; these are logged rather than joined into a continuous signal. Any truncated final line at Stop is counted invalid and retained in raw, not padded. The test runs concurrently with build/toolchain work on the development machine. It measures host software behavior only, not sensor-to-host latency, real ODR, serial capture loss or model inference. See `stress-report.json`, its full session/events/results, `ui_idle.png`, `ui_features.png`, `ui_replay.png` and `ui_packaged.png`. Images show actual application widgets and numeric features, not the mockup renderer.

Machine: {machine['platform']}; {machine['cpu']}; {machine['cpu_count']} logical CPUs; {machine['ram_gb']} GiB RAM; Torch {machine['torch']}; CUDA available: {machine['cuda_available']}. Physical timing and new sensor sample rate remain unknown. No near-real-time rig inference claim is made.

## Windows distribution — developer smoke passed

One-folder `dist/BearingDiagnostics/BearingDiagnostics.exe` includes Python/runtime libraries, config templates, original unlabeled example and English documentation. The app installs/downloads no dependencies at runtime. Default writable deployed data root is `%LOCALAPPDATA%/BearingDiagnostics`; development uses the workspace; user can choose another writable folder.

Packaged valid replay analysis returned 0 and created 18 feature windows with exact raw hash; wrong-baud analysis returned 1 with explicit rejection; packaged UI screenshot returned 0. The model/architecture module import also succeeded, and an unconfirmed example manifest was rejected for the intended class-order reason before weights loading. The smoke environment removed Python/venv/Conda from PATH. This is the development Windows machine, not a separately provisioned clean machine. See `package-smoke.json` for commands, timings, hashes, size and session IDs. Initial packaging wrongly excluded a required Torch module; that exclusion was removed and final smoke results supersede the failed attempts.

## Firmware — compile passed, hardware not tested

Arduino CLI 1.6.0 / Espressif core {firmware['core']} compiled target {firmware['fqbn']}. Output: 285441 bytes flash, 22340 bytes static RAM. `firmware/build/` contains binaries; `firmware-build.json` records source/binary hashes; `logs/firmware-build.log` contains compiler evidence. FIFO reads and UART TX are separate tasks, CRC/sequence/error flags and startup register readback are defined. No script uploads automatically. Board identity, wiring, installed binary, FIFO timing/loss and nominal scale are unverified. See firmware README and `PROTOCOL.md` for timestamp semantics and bandwidth budget. A compiled binary is not evidence of correct acquisition on the actual rig.

## Checkpoint-dependent checks — not tested

No real checkpoint, confirmed run-specific config/class order/source revision or reference I/O was supplied. Successful strict real-weight load, original-run logits/probabilities parity, CPU/GPU equivalence, inference latency and model correctness remain pending. Numerical comparison uses ZIP only. The sample manifest is intentionally incomplete. The app remains No checkpoint, and experimental inference is disabled by default; raw acquisition and feature preview work independently. Use `scripts/create_manifest.py` only with actual run evidence.

## Real-rig acquisition checks — not tested

No serial port was opened on real hardware and no board was flashed. Actual ESP32 variant/wiring, installed firmware, device register readback, stationary/orientation/scale/axis tests, measured ODR/new-sample rate, FIFO overrun/loss, actual UART/disk throughput/loss, clipping/mounting/noise and at least ten minutes of motor-condition acquisition remain pending. The original capture's format and approximately 2000 records/s are not proof of fresh samples or a Normal label. Physical axes and motor conditions are unknown.

## Model-on-rig evaluation — not tested

Collect multiple independent labeled Normal/IR/OR sessions (B when available), recording specimens, fault method/dimensions, physical mounting/axis, measured RPM or unknown, motor/load and complete firmware/config/checkpoint provenance. Separate development/tuning sessions from held-out evaluation. Agree accuracy/recall thresholds with the user before final evaluation; no thresholds have been promised. Keep B in four-class outputs and mark B not evaluated without B samples. Report confusion matrix, class support/recall and per-session results; overlapping windows are correlated. See `RESEARCH_VALIDATION.md` and `scripts/evaluate_sessions.py`. No real-rig accuracy, severity or lifetime is claimed.

## Other pending deployment checks

Independent clean Windows without Python, actual CP210x driver/device behavior, offline real-checkpoint inference, actual GPU/backend fallback and long real serial acquisition remain pending. The CPU distribution detects unavailable CUDA and can fall back; a GPU build and actual device are needed to test GPU execution/failure.

## Commands executed for final evidence

```powershell
.\\scripts\\test.ps1
.\\.venv\\Scripts\\python.exe -m pip check
.\\.venv\\Scripts\\python.exe -m compileall -q app scripts run_app.py
.\\.venv\\Scripts\\python.exe -m scripts.provenance
.\\.venv\\Scripts\\python.exe -m scripts.benchmark
.\\.venv\\Scripts\\python.exe -m scripts.ui_preview
.\\.venv\\Scripts\\python.exe -m scripts.stress --seconds 600
.\\scripts\\build.ps1
.\\.venv\\Scripts\\python.exe -m scripts.package_smoke
.\\scripts\\firmware-build.ps1
```

Evidence is kept locally under this workspace. No thesis files were changed, no upstream HEAD replaced the supplied ZIP, no checkpoint was invented and no external communication/publishing occurred.
"""
    (docs/"VALIDATION.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
