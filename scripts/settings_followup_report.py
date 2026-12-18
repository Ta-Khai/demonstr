"""Generate release evidence only after current source/package checks passed."""
import json
import xml.etree.ElementTree as ET
from app import __version__
from app.config import digest, resource_root


def main():
    root = resource_root()
    docs = root/"docs"
    suite = ET.parse(docs/"test-results.xml").getroot().find("testsuite")
    assert int(suite.attrib.get("failures", 0)) == int(suite.attrib.get("errors", 0)) == 0
    tests = int(suite.attrib["tests"])
    package = json.loads((docs/"package-smoke.json").read_text())
    frozen = json.loads((docs/"package-source-check.json").read_text())
    assert frozen["app_version"] == __version__ and frozen["source_hashes_match"]
    assert package["exe_sha256"] == frozen["exe_sha256"]
    assert all(r["returncode"] == r["expected"] for r in package["runs"])
    assert [r["stage"] for r in package["packaged_settings_checks"]] == ["apply", "restore"]
    assert all(r["passed"] and r["app_version"] == __version__ for r in package["packaged_settings_checks"])
    reports = []
    current = {str(p.relative_to(root)): digest(p) for p in (root/"app").glob("*.py")}
    core = json.loads((docs/"settings_followup/core-regression.json").read_text())
    assert all(core["unchanged_core"].values()) and core["configs_identical"]
    for scale in (100, 125, 150):
        r = json.loads((docs/f"settings_followup/scale_{scale}/report.json").read_text())
        assert r["app_version"] == __version__
        assert r["application_source_sha256"] == current
        assert r["source_hashes_before"] == r["source_hashes_after"]
        assert r["replay_summary"]["counts"]["features_only"] == 21
        reports.append(r)
    r = reports[1]
    report = {"app_version": __version__, "tests_passed": tests,
              "scope": "Saved physical capture audited read-only; workspace-copy replay; packaged offscreen Settings diagnostic; no new serial acquisition/flash",
              "original_source_hashes": r["source_hashes_before"],
              "source_unchanged_after_checks": True,
              "original_protocol": r["applied_original_profile"],
              "replay_counts": r["replay_summary"]["counts"],
              "qc_context": r["replay_summary"]["qc_context"],
              "settings_scale_simulations": [x["scale_simulation"] for x in reports],
              "package_exe_sha256": package["exe_sha256"],
              "packaged_settings_checks": package["packaged_settings_checks"],
              "application_source_sha256": current,
              "core_regression": core,
              "native_windows_interaction": "Not completed: computer-use JS kernel failed to write kernel assets (os error 3), including after reset. No new physical DPI claim.",
              "pending": ["Real checkpoint/config/reference I/O parity and opt-in inference", "Independent sample timing, scale/orientation, mounting/motor/load calibration", "Sustained physical acquisition and independent held-out rig evaluation", "Clean Windows machine and other physical DPI combinations"]}
    (docs/"SETTINGS_SERIAL_FOLLOWUP_REPORT.json").write_text(json.dumps(report, indent=2))
    hashes = "\n".join(f"| {n} | `{h}` |" for n, h in r["source_hashes_before"].items())
    text = f"""# Settings / Serial follow-up — {__version__}, 7 December 2026 (Asia/Bangkok)

## Delivered behavior

Implements SETTINGS_SERIAL_FOLLOWUP.txt on the prior UI revision. Settings is an isolated draft until successful Apply. Applied shows actual source name/path or Built-in/Custom/Model-locked, protocol, axis and window/stride. Fields prepopulate on reopen and restart. Inline success identifies Applied and saved plus the preference path; invalid device/feature/file/data-folder errors keep both old profiles and the saved file. Close dirty offers Apply/Discard/Cancel. Footer buttons stay outside the scrolling content. Configuration/model pages have an explicit dark surface to retain readable contrast.

Data-only preferences use validated snapshots/source hashes and atomic sibling-file replacement. Missing/changed profiles restore the last applied snapshot with a warning; corrupt preferences visibly use built-ins. Settings stay at the startup data root when recordings move. Actual port/axis/mode changes are persisted. No model or experimental opt-in is restored, even if extra model keys are injected into preferences. A model locks the actual feature settings; restart keeps only a preview snapshot. Existing manifest/hash/labels/weights-only gates remain in force.

New source includes app/preferences.py, app/settings.py and explicit offscreen diagnostics; app/ui.py, protocol.py, session.py and main.py carry integration/additive QC context. Core feature calculation, windowing, inference and configuration templates were not edited by this follow-up; byte hashes of app/features.py, windowing.py, inference.py and config.py plus all config JSON also match the preserved 0.1.0 archive (settings_followup/core-regression.json). Firmware was not edited or flashed by this task. All original QC counts/events/boundaries and flagged-frame exclusions remain. Newly written sessions additionally store applied-source attribution and qc_context. Historical recordings are never rewritten.

## Evidence that binary v2 was already applied

The original read-only user session is `C:/Users/vankh/AppData/Local/BearingDiagnostics/recordings/20261207T075927Z_188ed6e0`. Its session.json stores protocol **bd_binary_v2**, COM6, baud **921600**, raw_to_g **0.0039**, axis **x**, range 16 g, declared ODR 3200 Hz and unknown verified new-sample rate. It has model=null, experimental_enabled=false, 21 feature-only windows, Stopped and elapsed 3.994 s. The old dialog recreated blank path edits; those blank edits did not undo the in-memory profile. The empty field was a UI/persistence defect, not evidence that legacy decoding was used.

There are 11,425 parsed frames: seven startup-flagged frames excluded, leaving 11,418 accepted samples. Twenty-one 1024/512 windows and an uncovered tail of 154 samples agree with the source evidence. Original invalid count is two. Exact raw length is 275,697 bytes and SHA256 is `{r['source_hashes_before']['raw.stream']}`.

## Startup and Stop investigation

One Binary framing loss occurs before any sample and before a matching ok:true startup report. The following seven flags=1 frames have consecutive sequence numbers 0..6. Three status reports retain overrun_observations=1, queue_drops=0, max_fifo=7. This is a recorded startup overrun observation; seven flagged frames do **not** prove seven lost sensor samples. Independent sensor timing/loss is unknown.

The final byte is exactly 0x42 (`B`), immediately after a validated binary frame. The old decoder called it Unrecognized binary input. The new decoder recognizes only a structurally valid 1..23-byte v2 prefix at a validated boundary (expected magic/version/known flag bits). Explicit Stop adds stop_truncated_tail=1, preserving the invalid count/event/raw bytes. Garbage, unverified prefixes, wrong version/flags and full CRC-bad frames are not suppressed. At natural EOF the tail still remains a fault. A prefix cannot prove the unreceived payload or CRC; its recorded context is explicit.

Startup history is scoped only to pre-sample framing followed by matching startup and contiguous flagged sequences from zero before accepted samples. A complete nonconstant/nonclipped processed window permits the persistent **Startup warnings recorded (recovered)** notice. CRC/midstream framing, subsequent flags, gaps, counter increases, processing failures, backlog and serial silence remain actionable. Recovered means processing resumed after startup warnings; it makes no physical validity or exact sample-loss claim.

## Original evidence integrity

All four original files were hashed before/after every UI/replay check and remain identical. Replay reads identical copies under inputs/serial_followup and writes new sessions only under build/. The explicit Stop is reproduced at the original final-read boundary; the replay runs offline for complete-window processing and is not a new serial/throughput test.

| Original file | SHA256 before = after |
|---|---|
{hashes}

The new replay keeps invalid=2, device_error_flags=7, 21 windows and identical raw hash; additive context is startup_framing_recovery=1, startup_flag_frames=7, stop_truncated_tail=1, stream_invalid=0 and stream_flag_frames=0. No original count is erased or subtracted in stored evidence.

## Checks performed

**{tests} automated tests passed.** Coverage includes Apply/reopen/restart; Apply/Discard/Cancel; atomic-save failure/invalid profile rollback; missing/changed/corrupt saved settings; model-locked features and no model/opt-in restoration; small dialog footer; strict partial-prefix classification; live CRC/framing and status-counter faults; original saved-byte replay/raw/window invariants. Existing pipeline, parity, manifest, queue and UI regressions also pass.

Current screenshots in settings_followup/scale_100, scale_125 and scale_150 exercise draft, success, reopen, invalid draft, restart, copied-serial replay and QC Details. Separate Qt offscreen processes simulate 100/125/150% scale with a 910×441 logical main window. Apply remains visible outside scrolling content. These are simulations, not new physical monitor/DPI tests. The 0.2.0 gallery and full size matrix remain historical in ui_revision/ and archive/VALIDATION_0.2.0.md.

The final EXE's source hashes and frozen application bytecode match current local source (package-source-check.json). With Python/Conda removed from PATH, developer-machine package smoke verifies 18-window legacy analysis and original raw hash, wrong-baud rejection, Ready UI rendering, model-module import and intentional unconfirmed-manifest rejection. Separate packaged offscreen Settings invocations apply binary/feature profiles, confirm success, close/reopen with paths retained, reject an invalid file without changing binary config, then exit/relaunch and verify restored paths, model=None, opt-in=false. Captures are in settings_followup/package_settings/. These checks execute the packaged Qt widgets; they do not simulate user input through Windows.

Native Windows input automation could not initialize: the computer-use JS kernel returned “failed to write kernel assets ... path specified (os error 3)” again after reset. No physical DPI claim is made for this follow-up. The previous 0.2.0 native 1920×1080/125% result is historical only. No Windows display setting was changed.

## Artifacts

Keep the whole folder `dist/0.2.1/BearingDiagnostics/` beside BearingDiagnostics.exe, or extract `dist/BearingDiagnostics-0.2.1-win-x64.zip`. The older `dist/BearingDiagnostics/` was retained because it may be in use; close the old app and open the versioned executable. ZIP CRC/content and SHA256 are verified by the release step; final archive hash is recorded in dist/release.json.

EXE SHA256: `{package['exe_sha256']}`. Source, English guide, protocol/schema notes, current checks and clearly historical evidence are included. Full board backup binaries are not bundled in the application ZIP.

## Hardware already performed elsewhere / pending gates

HARDWARE_FLASH_20261207.md/json supersedes earlier “not flashed” statements **only for those dated hardware checks**: ESP32-D0WD-V3, verified full 4 MB original backup, FIFO firmware bearing-fifo-0.1.0 on COM6, expected startup registers; second 10-second no-reset capture with 32,327 zero-flag frames, no CRC/framing/sequence gaps, zero queue drops, FIFO max7. Around 3232 FIFO reads/s is read-counter evidence, not calibrated sensor sample timing. This follow-up opens no physical serial port and performs no flash/rollback.

Still pending: independent scale/gravity/orientation, mounting/noise/clipping with confirmed motor/load/RPM, calibrated new-sample timing, >=10-minute physical acquisition and loss/latency checks. No real checkpoint/run config/reference tensors were supplied: actual-weight load/parity/logits, inference latency, CPU/GPU equivalence and real probability inspection remain pending. Rig classification needs independent labeled sessions, held-out evaluation and agreed thresholds; accuracy/recall/severity/lifetime is not claimed. Clean Windows without Python, actual GPU fallback and physical display combinations beyond historical observations remain untested. The original capture's label/motor state is unknown.

The 600-second software stress and numerical feature comparison from 0.1.0/0.2.0 remain historical supporting evidence, not newly run real serial/model tests. See ACCEPTANCE_GATES.md and RESEARCH_VALIDATION.md. No thesis source, upstream ZIP, original recording, firmware or inference opt-in was changed.
"""
    (docs/"VALIDATION.md").write_text(text, encoding="utf-8")
    (docs/"SETTINGS_SERIAL_FOLLOWUP_REPORT.md").write_text(text, encoding="utf-8")
    print(json.dumps({"version": __version__, "tests": tests, "scales": [100, 125, 150], "package_settings": "passed"}))


if __name__ == "__main__":
    main()
