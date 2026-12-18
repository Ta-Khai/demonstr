"""Assemble acceptance evidence after current frozen/package checks complete."""
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
from app.config import resource_root,load_json,digest


def main():
    root=resource_root();docs=root/"docs";out=docs/"model_sensor_integration"
    parity=load_json(out/"parity.json");cal=load_json(out/"calibration.json");comp=load_json(out/"compare.json");pkg=load_json(out/"package-smoke.json");frozen=load_json(docs/"package-source-check.json")
    assert len(parity["models"])==len(pkg["models"])==5
    assert pkg["exe_sha256"]==frozen["exe_sha256"] and frozen["app_version"]=="0.4.0" and frozen["source_hashes_match"]
    assert all(r["returncode"]==r["expected"] for r in pkg["runs"])
    suite=ET.parse(docs/"test-results.xml").getroot().find("testsuite");assert int(suite.attrib["failures"])==int(suite.attrib["errors"])==0
    tests=int(suite.attrib["tests"])
    transfer=load_json(root/"checkpoints/selected_20261217/TRANSFER_MANIFEST.json")
    files=[f for b in transfer["bundles"] for f in b["files"]]
    assert len(files)==45
    for f in files:assert digest(root/"checkpoints/selected_20261217"/f["local_path"])==f["sha256"]==f["local_sha256"]
    assert comp["rows"]==10 and comp["skipped"]==comp["predicted"]==5 and comp["snapshot_export_roundtrip"]
    source=load_json(root/"inputs/reviewed_reference_20261217/provenance.json")
    for p,h in source["source_sha256"].items():assert digest(root/"inputs/reviewed_reference_20261217"/p)==h
    runtime=[];table=[]
    for model in pkg["models"]:
        meta=load_json(root/model["session"]);metrics=meta["summary"]["metrics"]
        runtime.append({"id":model["id"],"metrics":metrics,"scope":"Independent EXE process, CPU, one predicted and one QC-invalid synthetic audit window; RSS samples include both; development load, not realtime/rig benchmark"})
        ref=next(m for m in parity["models"] if m["id"]==model["id"])
        assert ref["strict_load"]
        for r in ref["results"]:assert r["input_max_abs"]<=2e-6 and r["logit_max_abs"]<=2e-5
        table.append(f"| {ref['id']} | {ref['model']} | {ref['parameters']:,} | {metrics['inference_ms']['p50']:.2f} | {metrics['rss_mb']['p50']:.1f} |")
    (out/"runtime_metrics.json").write_text(json.dumps(runtime,indent=2))
    shutil.copy2(docs/"test-results.xml",out/"test-results.xml");shutil.copy2(docs/"package-source-check.json",out/"package-source-check.json")
    statuses={"software_tests":tests,"transferred_file_hashes_verified":45,"strict_real_checkpoints":5,
              "arithmetic_parity":"two nonconstant synthetic windows, actual weights, CPU/eval, all five",
              "calibration":"six-pose parameters and independent static CSV checks reproduced without validation fitting",
              "compare":"same signal/two windows, one clipped-axis case rejected for all five; per-model fault/cancel unit regression",
              "mounted_baseline":"Software/UI/QC available; not measured on mounted rig in this task; needs user mounting/motor-off cooperation",
              "rig_accuracy":"Not evaluated","training_revision_status":"unknown","reviewed_implementation_revision":source["reviewed_implementation_revision"],
              "native_packaged_ui":"Windows input: maximize, Sensor setup open/Escape, Compare open/Escape, Settings model tab/opt-in off, close; no hardware capture",
              "exe_sha256":pkg["exe_sha256"],"weights_copies_in_runtime_zip":0}
    (out/"acceptance.json").write_text(json.dumps(statuses,indent=2))
    text=f"""# Model / sensor integration report — 0.4.0, 17 December 2026

## Outcome and boundaries

Integrated exactly the five approved real checkpoint bundles, provisional XYZ calibration, signed mounted vertical projection, catalog selection and offline Compare models. Source is root app/configs/scripts/tests. Demonstration and the submitted0.3.0 artifacts are retained unchanged. No thesis/slides, training or firmware flash was performed. Transport-root-cause investigation remains paused; raw/QC/continuity safeguards remain active.

**Mounted rig baseline has not been measured in this task.** The operator must secure the same sensor in its actual measurement position, stop the motor and confirm readiness. The application provides the10-second capture/QC flow; no stored table-tilt direction is installed as a default rig vector. Static checks/CWRU reports/synthetic parity do not establish rig classification accuracy, dynamic sensor accuracy, fault severity or lifetime.

## Checkpoints, mapping and source evidence

Approved bundles are EXP0018 ResNet18 seed44; EXP0054 ResNet18-SE seed44 (main); EXP0058 Zhou-CNN-ViT seed42; EXP0059 WDCNN seed42; EXP0063 Fca-ResNet34 seed43. All45 weight/config/report file SHA256 values were rechecked against both remote/local fields in checkpoints/selected_20261217/TRANSFER_MANIFEST.json before loading and again at final report generation. Original files were not rewritten. configs/model/catalog.json and selected/*.manifest.json / *.features.json / *.run.yaml describe the application mapping. Manifests also hash the transfer manifest and companion run config and enforce consistency of architecture, inputs, labels, window/stride, CWT and training rate.

The reviewed implementation revision is `{source['reviewed_implementation_revision']}`. Actual source files were read from pc-cua-du and stored/hash-checked under inputs/reviewed_reference_20261217. It is the current reviewed checkout, **not a claimed historical training revision**. training_revision_status=unknown is retained in manifests/UI/exports and does not permanently block user-enabled experimental inference. Companion YAML and reviewed preparation/DataLoader label indexing agree on Normal=0,B=1,IR=2,OR=3. Normal is the source spelling for N. labels_confirmed describes this checked companion/source mapping, not an independently recovered historical commit or a proof obtainable from weight tensors alone. Validation-based selection evidence was supplied; no test metric was used to change the five selections.

ResNet18/SE receive GASF then CWT2x224x224; SE is appended after layer4. Zhou uses numeric GADF1x224x224 with the checkpoint implementation's multiscale CNN and1024-dimensional,196-patch-token Transformer groups2/2/6. WDCNN uses normalized raw1D1x1024, five Conv1D blocks, first kernel64/stride16 and hidden100. Fca-ResNet34 takes GADF1x224x224, applies Jet inside the model once, then ResNet34 blocks3-4-6-3 with Fca. The source calls these paper/project reconstructions; this task establishes checkpoint/current-implementation compatibility, not fidelity to external author code.

The run YAMLs all use1024-sample windows and overlap512; source sliding_window advances window_size-overlap=512. Preview remains GASF/GADF/CWT from the same selected window. WDCNN receives that same window's float32 per-window min-max [-1,1] raw, matching raw1d_memory -> normalize_per_window and DataLoader unsqueeze. Numeric GADF reaches Fca, with no earlier PNG/Jet conversion. No training augmentation runs at inference. Hash mismatch, feature/config mismatch and wrong state shapes fail closed; weights_only=True, strict state_dict, eval and inference mode remain.

## Real-weight arithmetic parity and measurements

scripts/model_sensor_parity.py runs two deterministic nonconstant synthetic audit windows through the actual weights in both the app and an independent runner using the reviewed source. The reference imports only dataset registry names from a stub; preprocessing/model definitions execute from the hashed reference files, with reference normalization/CWT and channel assembly. Same local CPU/eval/float32 environment and weights are used. This verifies numerical execution, not historical training environment reproduction or classification effectiveness.

All five strict loads succeed with finite four-logit outputs. Recorded max absolute and relative logit error, input tensor error and probability error are0 for these windows. Declared tolerances: features atol2e-6/rtol1e-6, logits atol/rtol2e-5, probabilities atol2e-6/rtol2e-5, chosen for float32 resize/operator rounding. They are not rig acceptance thresholds. Raw1D normalization and Jet endpoint/midpoint behavior also have focused tests. Exact source hashes, dtype/versions, outputs, errors and timings are in parity.json; no fake weights/predictions substitute for these real-weight checks.

Independent packaged-process measurements follow (one nonconstant predicted synthetic window per model after initialization; RSS p50 includes two processed windows, one QC-invalid). They are observations under current development load, **not statistical latency or peak-memory guarantees**. Model load times and a second pair of arithmetic forward timings are in parity.json; its RSS includes app+reference models and must not be interpreted as single-model memory.

| EXP | Architecture | Parameters | Packaged inference ms (n=1) | Process RSS p50 MiB (n=2) |
|---|---|---:|---:|---:|
{chr(10).join(table)}

Compare loads models sequentially/lazily and does not hold all five resident. The GUI worker keeps the interface responsive; Stop waits for the current model/window. A previous completed session can retain its model as history context, so actual memory can exceed an isolated process measurement. Zhou is substantially slower/larger; source arithmetic forwards ranged roughly0.86-2.25 seconds. At declared rig ODR3200/stride512, a new window is due nominally every160ms; Zhou cannot meet that on this CPU, and other models may also lag after preprocessing/load. Live queue overload skips new feature windows explicitly and preserves raw if disk succeeds; it is not a promise of lossless real-time model processing. No new sustained live/serial benchmark was performed.

Environment details are recorded in environment.json. Distribution metadata reports PyWavelets1.10.0 while its module version string reports1.8.0; both values and version-file hash are retained rather than claiming an unobserved historical environment. Numeric parity uses the actual tested/bundled module. Torch is CPU; GPU/fallback and a clean independent Windows machine remain untested.

## Calibration and signed projection

scripts/calibration_audit.py recomputes offset/gain from the six original pose CSV means after2 host seconds and removal of flagged frames; coefficient error is0 within the1e-12 assertion. Profile configs/sensor/six_pose_provisional.json stores nominal-g input units, X/Y/Z order, provisional status, unknown sensor serial, expected device/FIFO firmware/ODR/range, date, method, raw/CSV/summary hashes and both independent validations. The old six_pose file's historical status was not edited. No validation refitting was used.

Chip-down corrected mean norm={cal['validations'][0]['mean_norm_g']:.15f}g, summary absolute error={cal['validations'][0]['summary_abs_error']}; tilted={cal['validations'][1]['mean_norm_g']:.15f}g, error={cal['validations'][1]['summary_abs_error']}. Tilted disjoint baseline/check direction change is about0.015944538deg, summary difference about2.3e-11deg. Its summary's12-second endpoint is rounded: reproducing the stored check mean uses host_elapsed>=6 through recorded end, not truncation exactly at12. This selection is explicit in calibration.json. There is no independently measured physical tilt-angle reference; these are static checks only. Six-pose fit sign consistency supports the sensor-axis convention, not dynamic angular/directional accuracy.

Runtime input is nominal_g after Decoder applies raw_to_g once. Corrected XYZ=(nominal-offset)*gain once. Mounted m and u=m/norm(m) are fixed in a session; Vertical=dot(u,corrected-m) retains sign. Positive is along measured static specific force in sensor coordinates, opposite is negative. It is never norm(XYZ). XYZ clipping is checked before calibration/subtraction/projection, even when a saturated orthogonal axis is hidden by the selected signal.

Baseline measurement is user-triggered only, after secure mounting/motor-off confirmation and Mounting ID. It captures10 seconds, excludes first2 seconds and rejects flags/invalid transport, counter increases, sequence/reset/read-time gaps, too few samples/time, clipping, nonfinite/zero vectors, invalid gravity norm, excessive axis variation or multi-segment mean/direction movement. Default provisional limits are24000 valid samples spanning7.5 read-time seconds, max read gap20000us, norm0.85..1.15g, axis std0.08g, segment direction2deg and mean span0.04g. The rationale/limits are configurable and saved. Norm near1g is only one check. Reusing a baseline verifies calibration hash, complete passing QC/duration metrics and matching unit/mean, plus explicit same-sensor/mount confirmation. Starting a new measurement invalidates the old active baseline immediately. Missing/malformed/failed-QC vectors are rejected.

Baseline records include exact accepted sequence/read-time bounds so the mean and stability checks can be reproduced from the preserved raw. Source hashes and mean/unit/QC/limits are snapshots; no default direction is taken from table validation. Changed sensor/mount/calibration requires remeasurement. Unknown sensor serial means identity cannot be verified electronically; operator confirmation is required and is not a calibration certificate. Settings restore file paths only; restart uses Legacy until explicit Apply, and model/experimental state remains off.

## Session, replay, Compare and export evidence

Session metadata deep-copies signal/model/config provenance. signals.csv separates nominal XYZ, corrected XYZ, selected signed signal and pre-projection clipping for accepted samples; flagged/raw-invalid bytes remain in raw/events and do not enter windows. Existing CRC/sequence/clock/flag boundaries remain. History reconstructs from raw with the original frozen signal snapshot. Replay/Offline uses a saved signal snapshot when present; legacy sessions without it remain readable and clearly Legacy unless the operator explicitly applies a new profile, producing a new session. Original raw is not rewritten.

The real EXP0054 was additionally run on the saved, unlabeled static chip-down raw with calibrated Z:73 predicted windows, history window1 selected successfully and source hash unchanged (single-static.json and screenshots). This is software/static-data execution, not evidence that the predicted class is correct or that motor/rig faults were diagnosed.

Real five-model Compare used two common synthetic audit windows with a synthetic QC-passing baseline created only under build/ for arithmetic tests. It is not installed as a rig baseline. The injected X saturation skips window1 for all five even when vertical Z looks plausible; window2 yields all five predictions. All10 result rows retain identical window IDs/ranges across models. ZIP export/source/signal-snapshot roundtrip passes; compare.json records the new session/export hashes. Additional unit-only probes test a model load failure does not block other models, explicit opt-in is mandatory and cancellation preserves partial output. These probes are not product model predictions. comparison.jsonl persists all rows despite the500-row table limit; per-model load/window errors carry reasons. Normal session and comparison exports include raw, signal/model snapshots, QC and results.

Training12000Hz, declared FIFO ODR3200Hz, observed read cadence and unverified physical sensor rate remain separate.1024 samples represent nominal320ms on rig vs85.33ms at training12kHz. No resampling/interpolation/window/scales substitution is added. PyWavelets sampling_period is not treated as changing fixed-scale coefficients or curing domain shift; CWT visualization refers to numeric scales, not verified physical-Hz interpretation. Window raw uses sample indices; Live uses FIFO-read timestamps. No sensor-to-host latency claim is made.

## Tests, UI and release

**{tests} automated regressions pass.** Existing parsing/QC/window/parity/manifest/Settings/history/terminal-state tests remain. New tests cover rotated signed projection with nonidentity offset/gain, orthogonal vibration, unstable/too-short/discontinuous/clipped/NaN/zero baselines, failed-QC reuse, identity hashes/confirmation, pre-projection clipping, unit separation/snapshot/export, catalog provenance, raw1D/Jet, actual selected-manifest hash/config tampering, saved sensor paths without auto-activation, failure-isolated/cancellable compare and reachable dialog footers. No actual hardware capture is mocked into a claim of physical validation.

Source Qt offscreen rendering/layout runs at100/125/150percent with1366x697,910x441 and520x420 logical clients; Monitor has no horizontal scroll, vertical scroll reaches content and Sensor/Compare footers remain accessible. Actual current Windows source-widget rendering was also checked programmatically:1536x864 logical screen, DPR1.25 (1920x1080 physical), Qt windows platform. Separate native Windows input was performed on this final packaged EXE: maximize Main, open Sensor setup (empty baseline, Legacy active, confirmation unchecked), Escape, open Compare (Experimental unchecked, export disabled), Escape, open Settings, switch Model settings with Ctrl+Tab (Experimental unchecked), Escape and close the idle app. Sensor/Compare action footers were visible. No Measure baseline, Serial or inference was started by these input actions. The initial1280x850 window extended below the available125percent desktop; maximize makes all main footers reachable, so use maximize on this display. These observations do not cover physical100/150percent displays. native_input.json records scope and EXE hash; screenshots of these input observations are in the implementation chat. Packaged offscreen integration UI and Settings Apply/reopen/restart also pass. Stored ui.json images explicitly state their separate rendering scope. Real-checkpoint/static-data Monitor/History screenshots show actual model outputs labeled Unvalidated, never fabricated probabilities.

The final EXE is dist/0.4.0/BearingDiagnostics/BearingDiagnostics.exe. All frozen module bytecode and source hashes match current root source; embedded configs match. Packaged smoke removes Python/Conda from PATH, opens Qt offscreen UI, verifies Settings and incomplete-manifest rejection, and loads/runs **all five real checkpoints via packaged manifests and external weights resolution**, preserving raw hash and rejecting the clipped window. Single original weights directory is used; no weights are embedded/duplicated in runtime artifacts. pip check/compilation checks pass. EXE SHA256 `{pkg['exe_sha256']}`.

Release ZIP: dist/BearingDiagnostics-0.4.0-runtime-win-x64.zip, with runtime/catalog/manifests, provisional calibration, schema, guide, report and evidence. Place the complete selected_20261217 directory once under runtime/weights/selected_20261217 on another PC. On this workspace, the EXE finds checkpoints/selected_20261217 directly. Missing/hash-mismatched bundles give explicit errors. Preserve names/relative layout. Runtime ZIP CRC/content/hash are checked by package_integration.py and recorded in dist/0.4.0/release.json. Original0.3.0 Demonstration/submitted packages are unchanged.

## Acceptance state and next user step

Software, five real-weight strict loads/current-source arithmetic parity, recorded-data static calibration reproduction, shared-window compare/QC/export, regression, rendering and developer EXE checks are complete. Mounted baseline acquisition and physical sensor/mount/direction behavior still require user cooperation. With sensor securely mounted and motor stopped, choose the correct device/port, open Sensor setup, enter Mounting ID, confirm same sensor and run Measure baseline; use Vertical only after it passes. Do not reuse the table-test direction or claim that passing static QC proves dynamic accuracy. No unattended physical capture/flash was performed.

Still unverified: historical per-run training commits/environment, independent sensor identity/scale/angular uncertainty and physical sampling timing, mounted/motor-on dynamics, sustained live inference/transport throughput, domain-shift effectiveness, held-out labeled rig classification and agreed accuracy/recall thresholds, actual GPU fallback, clean Windows and additional physical DPI combinations. CWRU validation selection and these static/software checks are not rig accuracy acceptance.

Evidence entry points: model_sensor_integration/parity.json, calibration.json, compare.json, single-static.json, runtime_metrics.json, environment.json, package-smoke.json, package-source-check.json, test-results.xml, acceptance.json; inputs/reviewed_reference_20261217/provenance.json and checkpoints/selected_20261217/TRANSFER_MANIFEST.json retain source/transfer provenance. Scripts model_sensor_parity.py, calibration_audit.py, integration_compare_check.py, integration_single_check.py and integration_package_smoke.py reproduce the independent software checks without opening a physical port.
"""
    (docs/"MODEL_SENSOR_INTEGRATION_REPORT.md").write_text(text,encoding="utf-8")
    (docs/"VALIDATION.md").write_text(text,encoding="utf-8")
    print(json.dumps(statuses,indent=2))


if __name__=="__main__":main()
