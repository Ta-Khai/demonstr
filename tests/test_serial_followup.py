import binascii
import struct
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import pytest
from app.config import load_json, resource_root, digest
from app.protocol import Decoder
from app.session import Session

ROOT = resource_root()
D = load_json(ROOT/"configs/device/bd_binary_v2.json")
F = load_json(ROOT/"configs/model/zip_preview.json")
COPY = ROOT/"inputs/serial_followup/20261207T075927Z_188ed6e0"


def frame(seq, flags=0):
    h = struct.pack("<2sBBIQhhh", b"BD", 2, flags, seq, 100+seq*313, 12, -23, 34)
    return h+binascii.crc_hqx(h, 0xffff).to_bytes(2, "little")


@pytest.mark.parametrize("prefix", [b"B", b"BD", b"BD\x02", frame(1)[:17]])
def test_only_aligned_valid_binary_prefix_is_a_proven_tail(prefix):
    d = Decoder(D)
    events = d.feed(frame(0)+prefix)
    events += d.feed(b"", final=True)
    assert d.final_tail and d.final_tail["hex"] == prefix.hex()
    assert events[-1] == ("invalid", "Truncated final binary frame")


@pytest.mark.parametrize("data", [b"B", b"junkB", frame(0)+b"junkB", frame(0)+b"BD\x03", frame(0)+b"BD\x02\x80"])
def test_garbage_or_unverified_prefix_is_not_suppressed(data):
    d = Decoder(D)
    events = d.feed(data, final=True)
    assert not d.final_tail
    assert any(k == "invalid" for k, _ in events)


def test_crc_and_midstream_framing_stay_current(tmp_path):
    s = Session(tmp_path, D, F, "unit-test-only")
    d = Decoder(D)
    broken = bytearray(frame(2))
    broken[12] ^= 1
    try:
        s._consume(d.feed(frame(0)+frame(1)+bytes(broken)+b"garbage"+frame(3)))
        assert s.counts["invalid"] >= 1
        assert s.qc_context()["stream_invalid"] >= 1
        assert s.counts["startup_framing_recovery"] == 0
        from app.ui import MainWindow
        ui_state = SimpleNamespace(last_model_error=None, preference_warnings=[], session=s)
        assert "Invalid data detected" in MainWindow.operational_notice(ui_state, s.snapshot())
    finally:
        s.results.close()
        s.events.close()


def test_recorded_stop_replay_preserves_raw_windows_and_fault_totals(tmp_path):
    meta = load_json(COPY/"session.json")
    s = Session(tmp_path, meta["device"], meta["feature_config"], COPY/"raw.stream",
                specimen={"true_label": "unknown", "notes": "Test replay of saved bytes, not a new hardware session"})
    original_consume = s._consume
    def consume(events):
        original_consume(events)
        if s.counts["sample"] == meta["summary"]["counts"]["sample"]:
            s.stop()  # Reproduce the explicit Stop represented by the saved session.
    s._consume = consume
    s.start()
    assert s.done.wait(20)
    assert s.error is None and s.state == "Stopped"
    assert digest(s.path/"raw.stream") == meta["raw_sha256"]
    assert s.counts["sample"] == 11425 and s.counts["device_error_flags"] == 7
    assert s.counts["invalid"] == 2 and s.counts["features_only"] == 21
    assert s.counts["startup_framing_recovery"] == 1
    assert s.counts["startup_flag_frames"] == 7 and s.startup_recovered
    assert s.counts["stop_truncated_tail"] == 1
    assert s.qc_context()["stream_invalid"] == 0 and s.qc_context()["stream_flag_frames"] == 0
    assert s.meta["decoder_final_tail"]["hex"] == "42"
    assert s.previous_device_status["overrun_observations"] == 1
    assert s.counts["status_overrun_increases"] == 0
    assert s.meta["summary"]["tails"][-1]["uncovered_tail_samples"] == 154


def test_new_overrun_counter_is_an_actionable_fault(tmp_path):
    s = Session(tmp_path, D, F, "unit-test-only")
    try:
        s._consume([("status", {"overrun_observations": 1, "queue_drops": 0})])
        s._consume([("status", {"overrun_observations": 2, "queue_drops": 1})])
        assert s.counts["status_overrun_increases"] == 1
        assert s.counts["status_queue_drop_increases"] == 1
        from app.ui import MainWindow
        ui_state = SimpleNamespace(last_model_error=None, preference_warnings=[], session=s)
        assert "Device error counter increased" in MainWindow.operational_notice(ui_state, s.snapshot())
    finally:
        s.results.close()
        s.events.close()


def test_natural_eof_does_not_suppress_a_partial_frame(tmp_path):
    from app.ui import MainWindow
    meta = load_json(COPY/"session.json")
    s = Session(tmp_path, meta["device"], meta["feature_config"], COPY/"raw.stream", "offline").start()
    assert s.done.wait(20) and s.error is None
    assert s.state == "Completed" and s.counts["stop_truncated_tail"] == 0
    assert s.qc_context()["stream_invalid"] == 1
    ui_state = SimpleNamespace(last_model_error=None, preference_warnings=[], session=s)
    assert "Invalid data detected" in MainWindow.operational_notice(ui_state, s.snapshot())
