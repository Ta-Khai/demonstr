"""Regression fixtures are exact slices of the two immutable real-session ZIPs."""
import binascii
from copy import deepcopy
import json
from pathlib import Path
import struct
from types import SimpleNamespace
import pytest
from app.config import digest, load_json, resource_root
from app.protocol import Decoder
from app.session import Session
from scripts.serial_evidence import direct_scan, transitions

ROOT = resource_root()
D = load_json(ROOT/"configs/device/bd_binary_v2.json")
F = load_json(ROOT/"configs/model/zip_preview.json")


def collect(data, chunk):
    d, result = Decoder(D), []
    for i in range(0, len(data), chunk):
        result.extend(d.feed(data[i:i+chunk]))
    return result+d.feed(b"", final=True)


@pytest.mark.parametrize("session,crc_errors,gaps", [
    ("20261207T090636Z_4f6c562c", 0, 1),
    ("20261207T091512Z_841cc882", 3, 5),
])
def test_real_fault_fixtures_keep_all_errors_and_raw(session, crc_errors, gaps, tmp_path):
    fixture = ROOT/"docs/serial_repeat"/session
    provenance = load_json(fixture/"provenance.json")
    path = fixture/"fault-region.bin"
    raw = path.read_bytes()
    assert digest(path) == provenance["fixture_sha256"]
    expected = collect(raw, len(raw))
    for chunk in (1, 23, 24, 4096):
        assert collect(raw, chunk) == expected
    assert sum(kind == "invalid" and value == "CRC mismatch" for kind, value in expected) == crc_errors
    s = Session(tmp_path, D, F, "fixture only; no serial")
    try:
        s._consume(expected)
        assert s.counts["sequence_gap"] == gaps
        assert s.qc_context()["stream_invalid"] > 0
        assert s.counts["startup_framing_recovery"] == s.counts["stop_truncated_tail"] == 0
        from app.ui import MainWindow
        ui = SimpleNamespace(last_model_error=None, preference_warnings=[], session=s)
        assert "Invalid data detected" in MainWindow.operational_notice(ui, s.snapshot())
        valid = [r for r in direct_scan(raw) if r["crc_ok"]]
        jumps = transitions(valid)
        assert len(jumps) == gaps
        assert all("skipped_sequence_positions_local" not in r for r in jumps if r["direction"] == "backward_or_replay")
        if crc_errors:
            assert [r["direction"] for r in jumps].count("backward_or_replay") == 2
            assert [(r["previous_sequence"], r["sequence"]) for r in jumps] == [
                (98595, 98606), (98607, 98606), (98607, 98606), (98606, 98609), (98624, 98635)]
    finally:
        s.results.close()
        s.events.close()
    assert path.read_bytes() == raw


@pytest.mark.parametrize("kind", ["startup", "status"])
def test_partial_text_marker_after_garbage_never_becomes_binary_header(kind):
    report = {"protocol": 2, "kind": kind}
    line = b"#BD2 "+json.dumps(report).encode()+b"\n"
    h = struct.pack("<2sBBIQhhh", b"BD", 2, 0, 0, 12345, 1, 2, 3)
    frame = h+binascii.crc_hqx(h, 65535).to_bytes(2, "little")
    raw = b"ROM boot garbage\r\n"+line+frame
    expected = collect(raw, len(raw))
    assert expected[0] == ("invalid", "Binary framing loss")
    assert expected[1] == (kind, report) and expected[2][0] == "sample"
    for size in range(1, len(line)+1):
        assert collect(raw, size) == expected
    for split in range(raw.index(b"#"), raw.index(b"#")+len(b"#BD2 ")+1):
        d = Decoder(D)
        assert d.feed(raw[:split])+d.feed(raw[split:], final=True) == expected


@pytest.mark.parametrize("prefix", [b"B", b"BD", b"#", b"#B", b"#BD", b"#BD2"])
def test_bounded_garbage_recovery_preserves_partial_magic(prefix):
    continuation = b"D\x02" if prefix == b"B" else b"\x02"
    if prefix.startswith(b"#"):
        report = b'#BD2 {"protocol":2,"kind":"status"}\n'
        continuation = report[len(prefix):]
        expected = "status"
    else:
        h = struct.pack("<2sBBIQhhh", b"BD", 2, 0, 4, 12345, 1, 2, 3)
        report = h+binascii.crc_hqx(h, 65535).to_bytes(2, "little")
        continuation = report[len(prefix):]
        expected = "sample"
    d = Decoder(D)
    assert d.feed(b"x"*4097+prefix) == [("invalid", "Unrecognized binary input")]
    assert len(d.buf) == len(prefix)
    assert d.feed(continuation, final=True)[0][0] == expected


def test_serial_reader_saves_exact_immutable_chunks_and_closes_once(tmp_path, monkeypatch):
    import app.session as mod
    raw = (ROOT/"docs/serial_repeat/20261207T091512Z_841cc882/fault-region.bin").read_bytes()
    state = {"opens": 0, "closes": 0, "read_bytes": 0}
    class FakeSerial:
        def __init__(self, *args, **kwargs):
            state["opens"] += 1
            self.pos = 0
        def __enter__(self):
            return self
        def __exit__(self, *args):
            state["closes"] += 1
        @property
        def in_waiting(self):
            return min(23, len(raw)-self.pos)
        def read(self, n):
            result = raw[self.pos:self.pos+n]
            self.pos += len(result)
            state["read_bytes"] += len(result)
            if self.pos == len(raw):
                s.stop()
            return bytes(result)
    monkeypatch.setattr(mod.serial, "Serial", FakeSerial)
    s = Session(tmp_path, D, F, "FAKE_ONLY", "serial")
    s.start()
    assert s.done.wait(10) and s.error is None
    assert state == {"opens": 1, "closes": 1, "read_bytes": len(raw)}
    assert (s.path/"raw.stream").read_bytes() == raw
    assert s.counts["sequence_gap"] == 5 and s.qc_context()["stream_invalid"] > 0
