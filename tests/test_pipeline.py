import binascii
import importlib.util
import json
from pathlib import Path
import struct
import sys
import time
import numpy as np
import pytest
import torch
from app.config import digest, load_json, resource_root
from app.features import Features, normalize
from app.protocol import Clock, Decoder, Sample
from app.session import Session
from app.windowing import Windows

ROOT = resource_root()
DEVICE = load_json(ROOT/"configs/device/legacy_adxl345.json")
FEATURE = load_json(ROOT/"configs/model/zip_preview.json")
REF = ROOT/"ml_reference/Bearing_GAF_HybridDL-data-pipeline-benchmark"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_legacy_arbitrary_chunks_headers_and_rejections():
    stream = b"DEVID = 0xE5\r\nt_us,ax_g,ay_g,az_g\r\n100,1,-2,3\n200,4,5,6\n300,nan,0,0\n400,inf,0,0\nwrong baud\n"
    for chunk_size in (1, 2, 5, 23, len(stream)):
        decoder = Decoder(DEVICE)
        events = []
        for i in range(0, len(stream), chunk_size):
            events += decoder.feed(stream[i:i+chunk_size])
        assert [v.t_us for k, v in events if k == "sample"] == [100, 200]
        assert sum(k == "startup" for k, v in events) == 2
        assert sum(k == "invalid" for k, v in events) == 3
    assert Decoder(DEVICE).feed(b"100,1,2,3", final=True)[0][0] == "invalid"
    assert Decoder(DEVICE).feed(b"4294967296,1,2,3\n")[0][0] == "invalid"
    assert Decoder(DEVICE).feed(b"DEVID = 0x00\n")[0][0] == "invalid"
    assert Decoder(DEVICE).feed(b"\xff\xfe\n")[0][0] == "invalid"


def test_binary_crc_fragmentation_and_recovery():
    p = load_json(ROOT/"configs/device/bd_binary_v2.json")
    h = struct.pack("<2sBBIQhhh", b"BD", 2, 0, 42, 123456789, -100, 200, -300)
    packet = h + binascii.crc_hqx(h, 0xFFFF).to_bytes(2, "little")
    assert len(packet) == 24
    for chunk in (1, 7, 24):
        d, events = Decoder(p), []
        for i in range(0, 24, chunk):
            events += d.feed(packet[i:i+chunk])
        assert len(events) == 1
        s = events[0][1]
        assert s.seq == 42 and s.t_us == 123456789
        np.testing.assert_allclose(s.xyz, [-.39, .78, -1.17])
    broken = bytearray(packet)
    broken[9] ^= 1
    events = Decoder(p).feed(bytes(broken)+packet, final=True)
    assert sum(k == "sample" for k, _ in events) == 1
    assert any(k == "invalid" for k, _ in events)
    assert binascii.crc_hqx(b"123456789", 0xFFFF) == 0x29B1


def test_clock_wrap_duplicate_gap_and_reset_are_distinct():
    c = Clock(DEVICE)
    def at(t):
        return c.accept(Sample(t, (0, 0, 0)))
    at(2**32-250)
    assert at(250) == (2**32+250, "wrap")
    assert at(250)[1] == "duplicate"
    assert at(1)[1] == "backward_or_reset"
    assert at(10000)[1] == "gap"
    c = Clock(DEVICE)
    c.accept(Sample(100, (0, 0, 0), 1))
    assert c.accept(Sample(200, (0, 0, 0), 3))[1] == "sequence_gap"


def test_window_overlap_boundary_and_uncovered_tail():
    w = Windows(1024, 512, 0, 16)
    result = []
    for i in range(1537):
        x = w.add(i*500, (i/1000, 0, 0))
        if x:
            result.append(x)
    assert [(x.start_sample, x.end_sample) for x in result] == [(1, 1024), (513, 1536)]
    np.testing.assert_array_equal(result[0].raw[512:], result[1].raw[:512])
    w.boundary()
    assert list(w.tails) == [{"segment": 1, "uncovered_tail_samples": 1}]
    for i in range(1023):
        assert w.add(i, (0, 0, 0)) is None


def test_gadf_sign_paa_and_constant_handling():
    cfg = dict(FEATURE, window=4, stride=2, image_size=2)
    f = Features(cfg)
    x = np.array([-1, -1, .5, .5], np.float32)
    a = f(x)
    # normalized PAA becomes [-1,1]; use asymmetric values to assert GADF sign.
    x = np.array([-1, 0, .5, 1], np.float32)
    a = f(x)
    c = np.array([-.5, .75])
    s = np.sqrt(1-c*c)
    assert a[1, 0, 1] == pytest.approx(s[0]*c[1]-c[0]*s[1], abs=1e-6)
    assert a[1, 0, 1] > 0
    np.testing.assert_allclose(a[1], -a[1].T, atol=1e-6)
    np.testing.assert_allclose(np.diag(a[0]), 2*c*c-1, atol=1e-6)
    np.testing.assert_array_equal(normalize(np.ones(4)), np.zeros(4))
    constant = f(np.ones(4))
    np.testing.assert_array_equal(constant[0], -np.ones((2, 2)))
    np.testing.assert_array_equal(constant[1:], np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        f(np.array([0, 1, np.nan, 3]))
    n = Features(dict(FEATURE, window=7, stride=2, image_size=3))
    np.testing.assert_allclose(n.m.numpy().T @ np.arange(7), [.5, 2.5, 5])


def test_numerical_parity_zip_training_and_demo(tmp_path):
    prepare = module("zip_prepare", REF/"src/prepare_data.py")
    demo = module("zip_demo_features", REF/"demo/demo_features.py")
    src = module("zip_src_features", REF/"src/features.py")
    rng = np.random.default_rng(20261206)
    capture = np.loadtxt(ROOT/"esp32_capture_921600.txt", delimiter=",")[:1024, 1].astype(np.float32)
    fixtures = {"capture": capture, "asymmetric": np.linspace(-2, 4, 1024, dtype=np.float32)**3,
                "impulse": np.eye(1, 1024, 97, dtype=np.float32)[0], "random": rng.normal(size=1024).astype(np.float32), "constant": np.ones(1024, np.float32)}
    f = Features(FEATURE)
    cwt_cfg = dict(FEATURE["cwt"], sampling_rate=FEATURE["training_fs_hz"], scales_array=f.scales)
    demo_cfg = {"cwt": FEATURE["cwt"], "sampling_rate": FEATURE["training_fs_hz"]}
    d = demo.FeatureExtractor(1024, 224, torch.device("cpu"), demo_cfg)
    e = src.FeatureExtractor(1024, 224)
    report = {}
    for name, raw in fixtures.items():
        normalized = prepare.normalize_per_window(raw)
        np.testing.assert_allclose(normalize(raw), normalized[0], atol=1e-7)
        gaf = prepare.create_gaf(normalized, 224)
        cwt = prepare.create_cwt(normalized, cwt_cfg, 224)
        reference = np.concatenate([gaf, cwt], axis=1)[0]
        actual = f(raw)
        demo_result = d(normalized, "gasf_gadf_cwt").numpy()[0]
        src_result = e(normalized, "gasf_gadf_cwt", torch.from_numpy(cwt)).numpy()[0]
        report[name] = {}
        for i, channel in enumerate(FEATURE["channel_order"]):
            diff = np.abs(actual[i]-reference[i])
            report[name][channel] = {"max_error": float(diff.max()), "mean_error": float(diff.mean())}
        np.testing.assert_allclose(actual, reference, atol=2e-6, rtol=1e-6)
        np.testing.assert_allclose(actual, demo_result, atol=2e-6, rtol=1e-6)
        np.testing.assert_allclose(actual, src_result, atol=2e-6, rtol=1e-6)
    assert f.scales[0] == 1 and f.scales[-1] == 128 and np.all(np.diff(f.scales) > 0)
    (ROOT/"docs/feature_parity.json").write_text(json.dumps({"scope": "ZIP only; historical training not confirmed", "atol": 2e-6, "rtol": 1e-6, "fixtures": report}, indent=2))


def test_real_recording_session_raw_integrity_and_tail(tmp_path):
    path = ROOT/"esp32_capture_921600.txt"
    s = Session(tmp_path, DEVICE, FEATURE, path).start()
    assert s.done.wait(30)
    assert s.error is None
    assert digest(s.path/"raw.stream") == digest(path)
    rows = [json.loads(x) for x in (s.path/"windows.jsonl").read_text().splitlines()]
    assert len(rows) == 18
    assert all(r["status"] == "features_only" and "prediction" not in r for r in rows)
    assert s.meta["summary"]["tails"][-1]["uncovered_tail_samples"] == 278
    assert s.counts["sample"] == 10006


def test_wrong_baud_rejected(tmp_path):
    s = Session(tmp_path, DEVICE, FEATURE, ROOT/"esp32_capture.txt").start()
    assert s.done.wait(10)
    assert "No valid samples" in s.error
    assert s.latest is None


def test_discontinuity_prevents_windows(tmp_path):
    path = tmp_path/"bad.csv"
    path.write_text("".join(f"{i*500},1,2,3\n" for i in range(700)) + "NaN row\n" + "".join(f"{(i+700)*500},1,2,3\n" for i in range(700)))
    s = Session(tmp_path, DEVICE, FEATURE, path).start()
    assert s.done.wait(10)
    assert s.counts["invalid"] == 1
    assert not s.history


def test_live_overload_and_stop_policy(tmp_path, monkeypatch):
    import app.session as mod
    class SlowFeatures:
        def __init__(self, c):
            pass
        def __call__(self, raw):
            time.sleep(.1)
            return np.zeros((3, 2, 2), np.float32)
    monkeypatch.setattr(mod, "Features", SlowFeatures)
    cfg = dict(FEATURE, window=16, stride=8, image_size=2)
    src = tmp_path/"fast.csv"
    src.write_text("".join(f"{i},0.1,{i%3},0.3\n" for i in range(1000)))
    s = Session(tmp_path, DEVICE, cfg, src, mode="replay", queue_size=1).start()
    assert s.done.wait(10)
    assert s.counts["skipped"] > 0
    assert s.counts["sample"] == 1000
    assert digest(s.path/"raw.stream") == digest(src)
    assert len(s.history) == 124


def test_manifest_rejects_unconfirmed_labels_and_hash(tmp_path):
    from app.inference import Inference
    m = load_json(ROOT/"configs/model/checkpoint_manifest.example.json")
    path = tmp_path/"model.json"
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="confirmed class order"):
        Inference(path)
    m.update(labels_confirmed=True, source_revision="unit test only", provenance="unit test only", checkpoint="weights.pth", sha256="0"*64, feature_config="feature.json", input_type="gasf_gadf_cwt")
    path.write_text(json.dumps(m))
    (tmp_path/"feature.json").write_text(json.dumps(FEATURE))
    (tmp_path/"weights.pth").write_bytes(b"invalid weights")
    with pytest.raises(ValueError, match="SHA256"):
        Inference(path)
