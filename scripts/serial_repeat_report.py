"""Assemble verified offline/packaged Serial investigation evidence."""
import json
import xml.etree.ElementTree as ET
from app import __version__
from app.config import digest, resource_root


def main():
    root = resource_root()
    docs = root/"docs"
    evidence = docs/"serial_repeat"
    before = json.loads((evidence/"before_fix.json").read_text())
    fixed = json.loads((evidence/"fixed/audit.json").read_text())
    source = json.loads((evidence/"lifecycle-source.json").read_text())
    package = json.loads((docs/"package-source-check.json").read_text())
    smoke = json.loads((docs/"package-smoke.json").read_text())
    real = json.loads((evidence/"package-real-raw.json").read_text())
    suite = ET.parse(docs/"test-results.xml").getroot().find("testsuite")
    assert not int(suite.attrib.get("failures", 0)) and not int(suite.attrib.get("errors", 0))
    assert package["app_version"] == __version__ and package["source_hashes_match"]
    assert package["exe_sha256"] == smoke["exe_sha256"] == real["exe_sha256"]
    assert all(c["returncode"] == c["expected"] for c in smoke["runs"])
    assert all(c["passed"] and c["app_version"] == __version__ for c in smoke["packaged_settings_checks"])
    assert fixed["decoder_source_sha256"] == digest(root/"app/protocol.py")
    assert digest(evidence/"decoder_before_0.2.1.py") == before["decoder_source_sha256"]
    assert source["firmware_source_matches_flashed_evidence"] and all(source["session_application_matches_shipped_0_2_1"].values())
    assert digest(root/"firmware/bearing_fifo_v2/bearing_fifo_v2.ino") == source["source_sha256"]["firmware/bearing_fifo_v2/bearing_fifo_v2.ino"]
    rows = []
    for old, new, packaged in zip(before["sessions"], fixed["sessions"], real["sessions"]):
        assert new["zip"] == old["zip"] == packaged["input_zip"]
        assert old["raw_sha256"] == new["raw_sha256"] == packaged["raw_sha256"]
        assert new["zip_sha256_before"] == new["zip_sha256_after"] == digest(root/new["zip"])
        assert new["ordered_events_identical_across_chunks"] and not old["ordered_events_identical_across_chunks"]
        assert {c["sample_digest"] for c in old["chunk_checks"]} == {c["sample_digest"] for c in new["chunk_checks"]}
        assert old["independent_valid_frames"] == new["independent_valid_frames"]
        assert old["discontinuities"] == new["discontinuities"]
        assert packaged["passed"] and packaged["model"] is None and not packaged["experimental_enabled"]
        rows.append(f"| {new['zip']} | {new['raw_bytes']:,} | {new['independent_valid_frames']:,} | {len(new['independent_crc_bad_candidates'])} | {len(new['discontinuities'])} | {new['original_summary']['counts']['features_only']} |")
    table = "\n".join(rows)
    hashes = "\n".join(f"- `{s['zip']}`: ZIP `{s['zip_sha256_before']}`; raw `{s['raw_sha256']}`." for s in fixed["sessions"])
    tests = int(suite.attrib["tests"])
    text = f"""# Repeated Serial investigation — {__version__}, 7 December 2026 (Asia/Bangkok)

## Outcome and scope

The two new stationary/motor-off sessions have **real midstream corrupted/repeated bytes in their saved raw**. Their Invalid data detected banner is justified and retained. Startup recovery and a Stop prefix do not explain these midstream events. The exact origin within firmware/UART/USB bridge/driver/host read remains unresolved; no corrective firmware, baud, sample-rate, scale or hardware change is justified by the current evidence alone.

A separate, definite host parser bug was reproduced and fixed: when garbage precedes a fragmented `#BD2 ` startup/status marker, resynchronizing on bare `BD` can consume the middle of that text marker as a binary header. This loses startup/status recognition and adds spurious CRC/framing events depending on chunking. Version {__version__} requires binary version byte 0x02 during resync and preserves the longest partial binary/text marker suffix when bounding garbage. It **does not repair or remove the raw midstream corruption**, change accepted sample values, suppress CRC/sequence faults or prove the transport repaired.

This task performed only offline ZIP/raw/source review, simulation and Windows builds. No physical COM port was opened, firmware flashed, EEPROM/eFuse changed or original ZIP/session modified. No repeated unchanged live test was requested. Inference remains opt-in/off with no checkpoint or predictions.

## Independent ZIP / raw audit

Both ZIP CRC checks pass. Every raw SHA256 matches its session.json; before/after whole-ZIP hashes match. Metadata application hashes match the shipped 0.2.1 build-info; reviewed firmware source hash matches the dated flashed-firmware evidence. All four member hashes, original counters/timing and minimal binary-slice provenance are retained in serial_repeat/before_fix.json and fixed/audit.json.

The independent scanner enumerates every raw `BD`+version-2 candidate by byte offset, calculates CRC16-CCITT-FALSE directly, and compares valid sequence/timestamp/order without using app counters. Full decoded frame count agrees exactly with independent CRC-valid candidates.

| ZIP | Raw bytes | CRC-valid decoded frames | CRC-bad v2 candidates | Sequence discontinuities | Original feature windows |
|---|---:|---:|---:|---:|---:|
{table}

Raw/ZIP fingerprints:

{hashes}

Both sessions use binary_v2/921600, axis X, nominal 0.0039 g/count, window1024/stride512 and ZIP preview training_fs12000; no resampling/calibration or rig-model compatibility is established. First duration32.719s, accepted104371 after seven startup flags; repeat duration36.682s, accepted117587 after seven flags. Accepted includes CRC-valid repeated frames, which are separately identified by sequence discontinuities. No skipped/failed feature windows were recorded. Last firmware status in both retains startup overrun_observations=1, fifo_risk_observations=0, queue_drops=0, max_fifo=7.

## First damaged region: about 3.3 s

Valid seq10307 at byte248864 ends at248888; next valid seq10311 begins at248960. The intervening **72 bytes contain64 zeros** and no valid binary header/CRC frame. Sequences10308..10310 have no CRC-valid record in the observed raw. Valid CRCs before/after agree. One midstream framing event and one sequence discontinuity remain faults. Exact missing sensor samples cannot be inferred from three absent sequence positions.

The 168-byte fixture serial_repeat/20261207T090636Z_4f6c562c/fault-region.bin covers offsets248840..249008 (end exclusive), with two valid frames on each side. It is an exact slice, not reconstructed/cleaned data.

## Repeat damaged region: about 30.6 s

All nine midstream invalid events and five sequence discontinuities are concentrated here. The three CRC-bad candidate offsets are2371990 (seq98608),2372054 (seq98608),2372118 (seq98595). They stay invalid; valid CRCs on other candidates do not imply unique delivery.

| Previous sequence | Next CRC-valid sequence | Next raw offset | Interpretation |
|---:|---:|---:|---|
| 98595 | 98606 | 2371942 | Forward skip of10 local sequence positions |
| 98607 | 98606 | 2372006 | Backward/replay, not unsigned forward loss |
| 98607 | 98606 | 2372070 | Backward/replay, not unsigned forward loss |
| 98606 | 98609 | 2372262 | Forward difference includes98607 already observed earlier |
| 98624 | 98635 | 2372654 | Forward skip of10 local sequence positions |

Seq98606 occurs **three times** at2371942/2372006/2372070 with byte-identical 24-byte frames, including timestamp30603394 and CRC. Seq98607 occurs twice at2371966/2372030, also byte-identical. The full64-byte blocks at2371942 and2372006 are identical; each contains valid98606, valid98607 and the first16 bytes of98608. The third block diverges after the valid98606 frame. This is direct raw evidence, not a decoder rendering duplicate.

There are also14 repeats of the8-byte motif `0000120028ffb2ca` at2371830 and16 repeats of `0000120026ffbd6d` beginning2372134. These and the64-byte copy pattern motivate a buffering/transfer investigation. A64-byte pattern alone **does not identify a USB packet, CP210x defect, UART defect or host bug**; packet boundaries were not captured.

Across this single startup/no-wrap capture,117612 sequence positions span0..117611;117591 distinct sequences have CRC-valid frames. The21 positions without a valid frame are98596..98605,98608,98625..98634. This is a unique-position description of saved transport evidence, **not an exact sensor-loss total**. Adding local forward differences gives a different result because of the replay; modular backward gaps must never be summed into billions. Five event counts are not five proven independent physical outages.

The 920-byte fixture serial_repeat/20261207T091512Z_841cc882/fault-region.bin covers2371782..2372702 (end exclusive). Its provenance.json lists every candidate's absolute/relative offset, sequence, timestamp, CRC and frame hash; hex.txt gives the complete unmodified slice.

## Host reader/writer, ownership and export review

app/session.py has one acquisition thread owning one serial handle and raw file. Each read returns an immutable bytes value; the same value is written/flushed to raw before Decoder.feed copies it into a private bytearray. Decoding cannot mutate the already-written bytes. Stop sets an event; the acquisition owner closes the handle/raw in its context, then finalizes/drains windows. UI drawing/history reads do not write raw. Export is disabled until done, then ZIPs existing files; it has no raw rewrite path. pySerial's local Win32 backend opens the COM handle exclusively, uses an overlapped ReadFile buffer per read and returns bytes sliced to the reported byte count.

A regression injects the exact damaged fixture through a fake serial reader in23-byte immutable reads: one open/close, exact total bytes, exact saved raw, same five discontinuities and visible midstream fault. This verifies the Python ownership/lifecycle path under controlled input; it does not execute/clear the real Windows driver, bridge, UART or device.

An observability limitation remains: pySerial in_waiting/read call ClearCommError but do not expose those returned CE flags to this app. The sessions therefore contain no host overrun/framing/parity error trace and no per-read offset/length/hash log. A timestamped independent read trace would help a later test, but modifying the backend or guessing buffer sizes is not a demonstrated repair.

## Firmware transmit review

The reviewed source is unchanged and matches HARDWARE_FLASH_20261207.json. Acquire owns SPI and its increasing sequence, copying Sample values through the FreeRTOS queue. One transmit task builds each24-byte record and calls Serial.write, then emits periodic ASCII status in the same task between frames. Startup is printed/flushed before those tasks start. No second application serial writer was found. The frame buffer is local to the TX task; the installed SDK uart.h documents copying all data into the TX ring before return when tx_buffer_size>0. Static review therefore finds no demonstrated shared-buffer lifetime or application text/frame interleaving bug explaining these raw copies.

That is not proof of fault-free firmware/driver execution. HardwareSerial::write returns the requested size unconditionally; esp32-hal-uart.c calls uart_write_bytes under a mutex and ignores its return. Firmware transmitted increments after the call, not after physical delivery. Stable queue_drops only covers the acquisition-to-TX queue; it does not measure UART/USB/host loss. Status counters, including nominal read cadence, cannot certify independent sensor timing or a clean downstream stream. Source/dependency hashes are in serial_repeat/lifecycle-source.json.

## Definite parser bug, focused repair and verification

Before repair, one-byte chunks on both real raws fail to recognize startup and report one extra CRC error plus extra framing recovery; first recording also fails at24-byte chunks. All sample hashes are nevertheless unchanged, proving that bug does not explain the raw duplicated/corrupt midstream data. Exact pre-fix source with verified original SHA256 is preserved as decoder_before_0.2.1.py; before_fix.json records the actual results.

After repair, **all ordered events and sample digests match** for chunk1/23/24/4096/full on both complete raw files. The original midstream CRC/framing events and five/one discontinuities remain. Focused tests cover both exact fixtures and chunk splits, garbage followed by startup/status at every marker split, all partial magic suffixes after bounded garbage, retained QC/action notice, backward classification and fake serial byte ownership.

**{tests} full automated tests pass**, including11 new focused regressions. Core features/windowing/inference/session/raw-writing/configs are unchanged by this release; only protocol resync and version changed in production. Original Settings Apply/reopen/restart, no model/opt-in restoration and manifest gates remain tested. pip check and compileall pass.

Final EXE bytecode/source hashes match current source. Developer-machine smoke with Python/Conda removed from PATH verifies legacy18-window analysis/raw hash, wrong-baud rejection, Ready UI, manifest rejection and packaged offscreen Settings Apply/reopen/restart/error rollback (model=None, opt-in=false). Additional frozen-EXE offline analysis of copies of **both new raws** reproduces201/227 feature windows, all sample/invalid/flag/sequence totals, exact raw hashes, no skips/failures/model. EOF correctly remains Completed with invalid trailing prefix; it is not relabeled as user Stop. See package-real-raw.json and package-source-check.json.

EXE: dist/0.2.2/BearingDiagnostics/BearingDiagnostics.exe. EXE SHA256 `{package['exe_sha256']}`. Keep its complete folder or extract dist/BearingDiagnostics-0.2.2-win-x64.zip; close the older app first. ZIP CRC and document checks are performed by package_release; final archive fingerprint is in dist/release.json. The archive includes reports/minimal fixtures, not the complete new raw ZIPs or flash backup. Settings screenshots for this binary are serial_repeat/package_settings/. Full DPI matrices remain historical0.2.0/0.2.1 evidence; no new native Windows input/DPI test was performed.

## Next discriminating check — requires user/device cooperation

Prefer **one simultaneous UART-wire and Windows-raw acquisition** when a logic analyzer is available: high-impedance observation of ESP32 UART0 TX (normally GPIO1 on this confirmed classic board), common ground,921600 baud8N1, and a sufficiently fast analyzer. A qualified operator must confirm the board pin/voltage and attach probes. Capture the unchanged firmware's UART bytes while Windows records raw; retain both unmodified traces and align by sequence/timestamp/CRC, comparing the same damaged region. No firmware flash is needed.

- If the exact repeated/corrupt bytes already appear on the ESP32 TX wire, investigate firmware memory/queue/UART/ISR and physical TX integrity before USB/host. Do not infer the sensor alone caused malformed protocol records.
- If the UART trace is clean but Windows raw differs at those sequence IDs, focus on bridge/USB/driver/Win32/read-recording path. The present byte-ownership test narrows that path but does not exonerate real driver execution.
- If the fault does not occur or the analyzer itself overflows/decodes unreliably, the result is inconclusive. Preserve it; do not declare the issue fixed from a clean short run.

Without an analyzer, a minimal independent reader with per-read offset/length/hash and host CE flags could bypass UI/features, but an intermittent fault in a different capture cannot conclusively locate the layer. The COM port is exclusive, so two host readers cannot compare the same stream simultaneously. No unchanged30-second rerun, baud reduction, firmware update or hardware swap is being prescribed as a proven fix. Those remain conditional experiments after evidence review.

## Remaining gates

Midstream transport root cause and physical correction remain open. No sustained real acquisition, motor-on behavior, independent sample timing, scale/gravity/orientation/mounting validation or rig accuracy is certified. Real checkpoint/config/reference parity, successful real-weight inference/latency/GPU behavior and held-out labeled evaluation remain pending. Clean Windows without Python and additional physical monitor/DPI tests are also pending. Model opt-in remains off; no severity/lifetime/accuracy claim follows from these tests.

Reproduce the read-only audit in this workspace:

```powershell
.\\.venv\\Scripts\\python.exe -m scripts.serial_evidence 20261207T090636Z_4f6c562c.zip 20261207T091512Z_841cc882.zip --output docs/serial_repeat/fixed
```
"""
    (docs/"SERIAL_REPEAT_REPORT.md").write_text(text, encoding="utf-8")
    (docs/"VALIDATION.md").write_text(text, encoding="utf-8")
    print(json.dumps({"version": __version__, "tests": tests, "raw_sessions": 2, "cause": "midstream unresolved; separate parser resync bug fixed"}))


if __name__ == "__main__":
    main()
