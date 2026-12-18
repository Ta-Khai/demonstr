"""Offline, read-only ZIP/raw transport audit. Never imports/opens a serial port.

Usage: python -m scripts.serial_evidence session.zip [session2.zip] --output folder
"""
import argparse
import binascii
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import time
import zipfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_recording(path):
    before = sha(path.read_bytes())
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None, "ZIP CRC failure"
        members = {}
        for basename in ("session.json", "raw.stream", "events.jsonl", "windows.jsonl"):
            matches = [n for n in z.namelist() if Path(n).name == basename]
            assert len(matches) == 1, f"Expected one {basename}"
            members[basename] = matches[0]
        data = {n: z.read(member) for n, member in members.items()}
    meta = json.loads(data["session.json"])
    assert sha(data["raw.stream"]) == meta["raw_sha256"], "Raw hash differs from session metadata"
    return before, members, data, meta


def direct_scan(raw):
    """Enumerate raw BD/version-2 candidates independently of the app decoder."""
    candidates = []
    pos = 0
    while (pos := raw.find(b"BD\x02", pos)) >= 0:
        frame = raw[pos:pos+24]
        if len(frame) == 24:
            expected = binascii.crc_hqx(frame[:22], 0xffff)
            stored = int.from_bytes(frame[22:], "little")
            candidates.append({"offset": pos, "sequence": int.from_bytes(frame[4:8], "little"),
                               "timestamp_us": int.from_bytes(frame[8:16], "little"), "flags": frame[3],
                               "crc_expected": expected, "crc_stored": stored, "crc_ok": expected == stored,
                               "frame_sha256": sha(frame)})
        pos += 1
    return candidates


def transitions(valid):
    result = []
    for a, b in zip(valid, valid[1:]):
        delta = (b["sequence"]-a["sequence"]) % 2**32
        if delta == 1:
            continue
        direction = "duplicate_sequence" if delta == 0 else ("forward_skip" if delta < 2**31 else "backward_or_replay")
        row = {"previous_sequence": a["sequence"], "sequence": b["sequence"],
               "previous_offset": a["offset"], "offset": b["offset"], "direction": direction,
               "timestamp_delta_us": b["timestamp_us"]-a["timestamp_us"]}
        # This is a local sequence-position difference, never a sensor-loss estimate.
        if direction == "forward_skip":
            row["skipped_sequence_positions_local"] = delta-1
        result.append(row)
    return result


def decode_chunks(raw, device, size):
    from app.protocol import Decoder
    d = Decoder(device)
    h = hashlib.sha256()
    samples = hashlib.sha256()
    counts, reasons = Counter(), Counter()
    start = time.perf_counter()
    def consume(events):
        for kind, v in events:
            counts[kind] += 1
            if kind == "sample":
                encoded = struct.pack("<QdddIB", v.t_us, *v.xyz, v.seq, v.flags)
                samples.update(encoded)
                h.update(b"sample\0"+encoded)
            else:
                h.update(kind.encode()+b"\0"+json.dumps(v, sort_keys=True).encode()+b"\n")
                if kind == "invalid":
                    reasons[v] += 1
    step = size or len(raw)
    for offset in range(0, len(raw), step):
        consume(d.feed(raw[offset:offset+step]))
    consume(d.feed(b"", final=True))
    return {"chunk_size": size or "full", "counts": dict(counts), "invalid_reasons": dict(reasons),
            "sample_digest": samples.hexdigest(), "ordered_event_digest": h.hexdigest(),
            "final_tail": d.final_tail, "elapsed_s": time.perf_counter()-start}


def repeated_runs(raw, start, end, unit, minimum):
    result = []
    pos = start
    while pos+unit*minimum <= end:
        pattern = raw[pos:pos+unit]
        repeats = 1
        while pos+(repeats+1)*unit <= end and raw[pos+repeats*unit:pos+(repeats+1)*unit] == pattern:
            repeats += 1
        if repeats >= minimum:
            result.append({"offset": pos, "unit_bytes": unit, "repeats": repeats, "pattern_hex": pattern.hex()})
            pos += repeats*unit
        else:
            pos += 1
    return result


def audit(path, output):
    before, members, data, meta = read_recording(path)
    raw = data["raw.stream"]
    candidates = direct_scan(raw)
    valid = [c for c in candidates if c["crc_ok"]]
    if not valid:
        raise ValueError(f"{path.name}: no CRC-valid v2 frames; cannot derive sequence context")
    gaps = transitions(valid)
    duplicate_sequences = [s for s, n in Counter(c["sequence"] for c in valid).items() if n > 1]
    unique = len({c["sequence"] for c in valid})
    # Only meaningful for these captures with one startup and no uint32 wrap/reset.
    unique_absent = valid[-1]["sequence"]-valid[0]["sequence"]+1-unique
    chunk_checks = [decode_chunks(raw, meta["device"], n) for n in (1, 23, 24, 4096, 0)]
    identical = len({r["ordered_event_digest"] for r in chunk_checks}) == 1
    assert len({r["sample_digest"] for r in chunk_checks}) == 1, "Chunk-dependent sample decoding"
    assert len(valid) == chunk_checks[0]["counts"]["sample"] == meta["summary"]["counts"]["sample"]
    # Derive a compact fixture retaining two validated frames around the entire cluster.
    first = next(i for i, c in enumerate(valid) if c["offset"] == gaps[0]["previous_offset"]) if gaps else 0
    last = next(i for i, c in enumerate(valid) if c["offset"] == gaps[-1]["offset"]) if gaps else 0
    start, end = valid[max(0, first-1)]["offset"], valid[min(len(valid)-1, last+1)]["offset"]+24
    region = raw[start:end]
    dest = output/path.stem
    dest.mkdir(parents=True, exist_ok=True)
    (dest/"fault-region.bin").write_bytes(region)
    regional = [dict(c, relative_offset=c["offset"]-start) for c in candidates if start <= c["offset"] < end]
    provenance = {"input_zip": path.name, "zip_sha256": before, "raw_member": members["raw.stream"],
                  "raw_sha256": sha(raw), "offset_start_inclusive": start, "offset_end_exclusive": end,
                  "fixture_bytes": len(region), "fixture_sha256": sha(region), "candidates": regional,
                  "has_sequence_discontinuity": bool(gaps),
                  "note": "Exact bytes, no header repair, no scale/timing changes. Full recording remains in original ZIP. Without discontinuities this is initial frame context, not proof of a fault."}
    (dest/"provenance.json").write_text(json.dumps(provenance, indent=2))
    (dest/"hex.txt").write_text("\n".join(f"{off:08x}  {raw[off:min(off+16,end)].hex(' ')}" for off in range(start, end, 16)))
    repeats = repeated_runs(raw, start, end, 8, 3)+repeated_runs(raw, start, end, 64, 2)
    stored_events = [json.loads(line) for line in data["events.jsonl"].decode().splitlines()]
    midstream = [e for e in stored_events if e["kind"] == "invalid" and e["after_sample"] > 0 and "Truncated" not in str(e["detail"])]
    duplicate_frames = [{"sequence": seq, "offsets": [c["offset"] for c in valid if c["sequence"] == seq],
                         "byte_identical": len({c["frame_sha256"] for c in valid if c["sequence"] == seq}) == 1}
                        for seq in duplicate_sequences]
    after = sha(path.read_bytes())
    assert after == before
    return {"zip": path.name, "zip_sha256_before": before, "zip_sha256_after": after, "zip_crc_ok": True,
            "raw_bytes": len(raw), "raw_sha256": sha(raw), "raw_hash_matches_metadata": True,
            "member_sha256": {n: sha(b) for n, b in data.items()},
            "independent_valid_frames": len(valid), "independent_crc_bad_candidates": [c for c in candidates if not c["crc_ok"]],
            "first_sequence": valid[0]["sequence"], "last_sequence": valid[-1]["sequence"],
            "unique_valid_sequence_count": unique, "absent_valid_sequence_positions_in_observed_range": unique_absent,
            "absence_scope": "Only this single-epoch/no-wrap recording. Not sensor sample loss; local forward gaps must not be added across replay/backward transitions.",
            "discontinuities": gaps, "duplicate_frames": duplicate_frames, "repeated_runs": repeats,
            "original_summary": meta["summary"], "original_model": meta["model"],
            "last_device_status": meta.get("last_device_status"), "midstream_invalid_events": midstream,
            "chunk_checks": chunk_checks, "ordered_events_identical_across_chunks": identical,
            "fixture": provenance, "device": meta["device"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recordings", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    # Refuse any output that could replace an input ZIP or a live application recording.
    output = args.output.resolve()
    workspace = Path(__file__).resolve().parents[1]
    if not output.is_relative_to(workspace) or output == workspace or any(output == p.resolve() for p in args.recordings):
        p.error("Output must be a dedicated evidence folder inside the workspace")
    output.mkdir(parents=True, exist_ok=True)
    reports = [audit(path, output) for path in args.recordings]
    result = {"scope": "Offline existing ZIPs only; no physical port, flash, model, or original-file modification",
              "diagnostic_sha256": sha(Path(__file__).read_bytes()),
              "decoder_source_sha256": sha((Path(__file__).resolve().parents[1]/"app/protocol.py").read_bytes()),
              "sessions": reports}
    (output/"audit.json").write_text(json.dumps(result, indent=2))
    for r in reports:
        print(json.dumps({k: r[k] for k in ("zip", "independent_valid_frames", "duplicate_frames", "ordered_events_identical_across_chunks")}))


if __name__ == "__main__":
    main()
