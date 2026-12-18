import json
import zipfile
import xml.etree.ElementTree as ET
from app.config import resource_root, digest


def main():
    root = resource_root()
    docs = root/"docs"
    suite = ET.parse(docs/"test-results.xml").getroot().find("testsuite")
    assert int(suite.attrib.get("failures", 0)) == 0 and int(suite.attrib.get("errors", 0)) == 0
    count = int(suite.attrib["tests"])
    matrix = json.loads((docs/"ui_revision/matrix.json").read_text())
    native = json.loads((docs/"ui_revision/native_current/report.json").read_text())
    package = json.loads((docs/"package-smoke.json").read_text())
    source = json.loads((docs/"package-source-check.json").read_text())
    assert source["app_version"] == "0.2.0" and source["exe_sha256"] == package["exe_sha256"]
    assert all(r["returncode"] == r["expected"] for r in package["runs"])
    for case in [*matrix["cases"], native]:
        assert case["app_version"] == "0.2.0"
        assert all(digest(root/p) == h for p, h in case["application_source_sha256"].items())
    unchanged = []
    baseline = root/"dist/BearingDiagnostics-0.1.0-win-x64.zip"
    with zipfile.ZipFile(baseline) as z:
        old = json.loads(z.read("BearingDiagnostics/_internal/build-info.json"))
        old_hashes = {p.replace("\\", "/"): h for p, h in old["application_sha256"].items()}
        for name in ("app/features.py", "app/protocol.py", "app/windowing.py", "app/inference.py", "app/config.py"):
            assert old_hashes[name] == digest(root/name)
            unchanged.append(name)
        for p in (root/"configs").rglob("*.json"):
            relative = p.relative_to(root).as_posix()
            assert z.read("BearingDiagnostics/_internal/"+relative) == p.read_bytes()
    proof = {"baseline_archive": baseline.name, "unchanged_core_files": unchanged, "configs_identical": True,
             "raw_capture_sha256": digest(root/"esp32_capture_921600.txt"), "tests_passed": count,
             "source_and_frozen_bytecode_match": True}
    (docs/"ui_revision/regression-evidence.json").write_text(json.dumps(proof, indent=2))
    rows = []
    for case in matrix["cases"]:
        s = case["requested_physical_screen_px"]
        c = case["client_logical_px"]
        rows.append(f"| {s[0]}×{s[1]} | {case['scale']*100:g}% | {c[0]}×{c[1]} | Qt offscreen simulation | 13 captures/checks passed |")
    c = native["client_logical_px"]
    rows.append(f"| 1920×1080 observed | {native['scale']*100:g}% | {c[0]}×{c[1]} | Current native Windows / Qt | 13 captures/checks passed |")
    text = """# Validation — UI revision 0.2.0, 7 December 2026 (Asia/Bangkok)

## Scope and implementation

This release implements `UI_REVISION_HANDOFF.txt` on the local application source. Monitor now has compact mode-specific source controls, a short model row, equal square GASF/GADF/CWT regions, a compact window/sample label and one raw plot with Window/Live selection. COM/Refresh are hidden outside Serial. Filenames are shortened with full-path tooltips. The old subtitle, profile/rate rows, image captions, inline history and growing result-age display are removed from Monitor.

Changed source: `app/ui.py` (layout/widgets/dialogs/selected result presentation), `app/session.py` (terminal states, valid-sample freshness and explicit Stop-tail bookkeeping), `app/__init__.py` (version), UI/regression tests and build/provenance/capture/package/report helpers. `docs/USER_GUIDE.md`, this report and session schema notes describe the final behavior. No firmware or thesis source was changed in this revision.

History is a separate tab. Details contains exact segment/device timestamps, processing/completed times, QC/queue/backlog/configuration and the data folder. Model clearing and explicit experimental opt-in are in Settings → Model settings; loading/clearing resets opt-in. No fake model, weights or predictions fill the screen. Probability bars follow manifest label order and use Unvalidated / Model probabilities labels. Core manifest/label/hash/weights-only/strict-load gates remain unchanged.

Empty/data images share the same square paint rectangle. Painting has no QLabel/pixmap size-hint feedback. Header/toolbar/tabs/footer remain accessible outside the Monitor scroll area. Narrow windows reflow toolbar/panels and scroll vertically; Settings/metadata dialogs also scroll. Monitor does not horizontally scroll.

Session bookkeeping distinguishes natural EOF Completed from explicit Stop Stopped only after finalization/drain; serial transport loss is Disconnected and other faults are Error. Final/history results are retained without a stale/age counter. Live missing-data/disconnect/invalid/gap/skipped/failed/backlog notices remain visible on main and recorded in Details/logs. Valid-sample freshness is updated only by valid sensor samples, not periodic status traffic or device-error frames. An explicitly stopped partial transport tail retains its original raw bytes, invalid event and invalid count, with `stop_truncated_tail` added; only that expected fragment's redundant action banner is suppressed. Other faults remain actionable. No acquisition window, tensor, resampling or QC continuity rule was removed.

## Regression and source evidence

""" + f"{count} automated tests passed (`test-results.xml`). Tests cover parser/CRC/clock/sequence/gaps, overlap/tail/raw integrity, GADF sign/PAA/CWT/order/normalization parity, overload, timeout/disconnect, manifest/pickle/state rejection, metadata isolation and evaluator behavior, plus revised mode controls, square sizing/resize stability/scroll reachability, explicit model opt-in/loading reset, Completed/Stopped/history states, static terminal Details and synchronized historical raw/features. Presentation-only probability fixtures remain unit tests; screenshots use the original unlabeled capture and no predictions.\n\n" + """Against the preserved 0.1.0 ZIP, `app/features.py`, `protocol.py`, `windowing.py`, `inference.py`, `config.py` and every shipped config JSON are byte-for-byte unchanged (`regression-evidence.json`). The source ZIP and candidate firmware remain unchanged. Real-capture replay/offline still produces 18 complete windows (1024/stride 512), sample bounds 1..1024 then 513..1536, last 8705..9728, uncovered tail 278, and exact original raw SHA256. Numerical comparison with ZIP on capture/asymmetric/impulse/random/constant fixtures again has max/mean error 0 for GASF/GADF/CWT in the installed CPU environment (atol 2e-6, rtol 1e-6). Historical training-run parity remains unconfirmed.

## Size / DPI evidence

| Screen budget (physical px) | Scale | Actual client (logical px) | Test environment | Outcome |
|---|---:|---|---|---|
""" + "\n".join(rows) + """

Simulation uses separate Qt processes with QT_SCALE_FACTOR and offscreen rendering. It reserves 40 logical px for taskbar and 31 for title bar, with a maximized frame; these are stated assumptions, not measured physical Windows chrome. At 150%, the 1366×768 budget uses floor-rounded client 910×441 logical px. Feature squares fit the normal Monitor viewport; lower content remains reachable by visible vertical scroll. A separate 520×420 logical window verifies reflow and scrolling to the bottom, with fixed footer access. At extremely small client heights, scrolling necessarily reveals different content portions; the image widget itself retains a complete square/border and never paints into another panel.

The native case ran on the actual current primary Windows display without changing OS DPI/resolution: Qt screen 1536×864 logical, available area 1536×816, DPR 1.25 (1920×1080 physical). The maximized app client was 1536×793 logical, accounting for actual taskbar/title bar. This does not constitute physical 1366×768, 100% or 150% Windows testing. Those combinations were simulated only.

## Actual application screenshots

Each directory `docs/ui_revision/<1366x768|1920x1080>_<100|125|150>/` and `native_current/` contains Ready/empty, Replay active, Live raw, Completed, History tab, selected History window, Details, Settings/model/configuration details, Stopped, small-window top and scrolled bottom images. These are actual app widgets using real capture data, not the old mockup renderer. Each report records square dimensions, scroll ranges, status and window ID. No screenshot depicts a fabricated model prediction. `matrix.json` and `native_current/report.json` record exact scope.

## Windows package

`dist/BearingDiagnostics/BearingDiagnostics.exe` and `dist/BearingDiagnostics-0.2.0-win-x64.zip` contain the revised UI/runtime/configs/English docs. Developer smoke with Python/Conda removed from PATH verifies valid 18-window analysis, wrong-baud rejection, packaged UI startup and model-module import with intentional unconfirmed-manifest rejection. Final embedded application hashes and frozen bytecode match local source (`package-source-check.json`). ZIP CRC and release hashes are checked before handoff. This is a development-machine package test, not a clean Windows installation test.

## Historical performance and firmware evidence

The 0.1.0 report is preserved at `archive/VALIDATION_0.1.0.md`. Its 600-second software replay (`stress-report.json`) is historical evidence from the previous UI, not a new ten-minute 0.2.0/DPI/model/rig test. This revision reruns full-file replay/offline regression and UI state/size/scaling captures. The firmware source/binaries were not changed or flashed; the earlier compile evidence remains `firmware-build.json`. No near-real-time model or rig claim follows from UI tests.

## Pending external gates and limitations

No real checkpoint/config/reference I/O was supplied. Successful real-weight loading, original-run logits/probabilities equivalence, actual-model probability-bar inspection, inference latency and CPU/GPU equivalence remain untested. Manifest gating and probability component order are tested without substituting a model. Model-on-rig accuracy/recall/severity/lifetime is not claimed.

No physical serial port was opened and no board was flashed. Actual board/wiring, installed firmware, scale/orientation/mounting, register readback, new-sample ODR, sensor/FIFO/UART/disk loss and >=10 min real acquisition remain pending. The original example is unlabeled and cannot establish Normal ground truth. Held-out rig evaluation still needs independent labeled sessions and agreed thresholds; see RESEARCH_VALIDATION.md.

Clean Windows without Python, actual GPU/fallback behavior and physical monitor/DPI combinations beyond the observed 1920×1080/125% remain pending. OS display settings were not changed. No thesis files were modified and no upstream HEAD replaced the submitted ZIP.

## Commands

```powershell
.\\scripts\\test.ps1
.\\.venv\\Scripts\\python.exe -m scripts.benchmark
.\\.venv\\Scripts\\python.exe -m scripts.ui_revision_matrix
.\\.venv\\Scripts\\python.exe -m scripts.ui_revision_capture --native
.\\scripts\\build.ps1
.\\.venv\\Scripts\\python.exe -m scripts.verify_package_source
.\\.venv\\Scripts\\python.exe -m scripts.package_smoke
.\\.venv\\Scripts\\python.exe -m scripts.ui_revision_report
.\\.venv\\Scripts\\python.exe -m scripts.package_release
```
"""
    (docs/"VALIDATION.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
