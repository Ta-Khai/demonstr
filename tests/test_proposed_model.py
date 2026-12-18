"""No checkpoints are written; construction/forward fixtures live only in memory."""
import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torchvision import models
from app.config import load_json, resource_root
from app.features import Features, model_input, normalize
from app.inference import Inference
from app.vendor.models import build_model

ROOT = resource_root()
F = load_json(ROOT/"configs/model/proposed_gasf_cwt.json")
REF = ROOT/"docs/proposed_reference"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_proposed_selection_is_gasf_then_cwt_and_preserves_three_previews():
    x = np.sin(np.arange(1024)*.17).astype(np.float32)
    preview = Features(F)(x)
    selected = model_input(preview, F)
    assert preview.shape == (3, 224, 224) and selected.shape == (2, 224, 224)
    np.testing.assert_array_equal(selected, preview[[0, 2]])
    reference = module("final_features", REF/"src/features.py")
    expected = reference.FeatureExtractor(1024, 224)(normalize(x)[None], "gasf_cwt", torch.from_numpy(preview[2:3][None]))
    np.testing.assert_allclose(selected, expected.numpy()[0], atol=2e-6, rtol=1e-6)
    legacy = load_json(ROOT/"configs/model/zip_preview.json")
    np.testing.assert_array_equal(model_input(preview, legacy), preview)
    with pytest.raises(ValueError):
        model_input(preview[[0, 2]], F)


@pytest.mark.parametrize("fixture", ["asymmetric", "impulse", "constant"])
def test_preprocessing_matches_final_source_cwt_and_normalization(fixture):
    import pywt
    from typing import Optional
    tree = ast.parse((REF/"src/prepare_data.py").read_text())
    wanted = {"normalize_per_window", "build_cwt_scales", "create_cwt"}
    ns = {"np":np, "torch":torch, "pywt":pywt, "F":torch.nn.functional, "Optional":Optional}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted], type_ignores=[]), "final-preprocessing", "exec"), ns)
    x = np.arange(1024, dtype=np.float32)**1.1 if fixture == "asymmetric" else np.zeros(1024, np.float32)
    if fixture == "impulse":
        x[219] = 2
    normalized = ns["normalize_per_window"](x[None])
    np.testing.assert_array_equal(normalize(x), normalized[0])
    variant = dict(F["cwt"], sampling_rate=F["training_fs_hz"])
    variant["scales_array"] = ns["build_cwt_scales"](variant)
    cwt = ns["create_cwt"](normalized, variant, 224)
    np.testing.assert_allclose(Features(F)(x)[2], cwt[0,0], atol=2e-6, rtol=1e-6)


def test_construction_matches_final_submission_se_after_layer4():
    attention = module("final_attention", REF/"src/attention_modules.py")
    # Execute only the model construction definitions; no training/dataset imports.
    tree = ast.parse((REF/"src/models.py").read_text())
    wanted = {"_adapt_input_conv", "_build_torchvision_backbone", "TorchvisionBackbone"}
    namespace = {"nn": torch.nn, "torch": torch, "models": models,
                 "ATTENTION_VARIANTS": attention.ATTENTION_VARIANTS, "attach_attention": attention.attach_attention}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in wanted], type_ignores=[]), "final-model-definitions", "exec"), namespace)
    ref = namespace["TorchvisionBackbone"]("ResNet18-SE", 2, 4, False).eval()
    actual = build_model({"model": {"name": "ResNet18-SE", "pretrained": False},
                          "data": {"input_type": "gasf_cwt"}, "labels": {"Normal": 0, "B": 1, "IR": 2, "OR": 3}}).eval()
    assert actual.backbone.conv1.in_channels == 2 and actual.backbone.fc.out_features == 4
    assert list(actual.backbone.layer4._modules) == ["0", "1", "2"]
    assert actual.backbone.layer4[2].__class__.__name__ == "SEModule"
    assert {k: tuple(v.shape) for k,v in actual.state_dict().items()} == {k: tuple(v.shape) for k,v in ref.state_dict().items()}
    ref.load_state_dict(actual.state_dict(), strict=True)
    with torch.inference_mode():
        x = torch.randn(1, 2, 224, 224)
        torch.testing.assert_close(actual(x), ref(x), atol=0, rtol=0)


def manifest_files(tmp_path, **changes):
    m = load_json(ROOT/"configs/model/checkpoint_manifest.example.json")
    m.update(labels_confirmed=True, source_revision="unit test only", provenance="unit test only",
             checkpoint="not-written.pth", sha256="0"*64, feature_config="features.json")
    m.update(changes)
    (tmp_path/"features.json").write_text(json.dumps(F))
    path = tmp_path/"manifest.json"
    path.write_text(json.dumps(m))
    return path


@pytest.mark.parametrize("change,error", [({"input_type":"gasf_gadf_cwt"}, "input_type"),
                                         ({"architecture":"ResNet18-CBAM"}, "ResNet18-SE"),
                                         ({"label_order":["N","IR","OR"]}, "four confirmed"),
                                         ({"label_order":["N","B","IR","OR"],"labels_confirmed":False}, "confirmed class order")])
def test_manifest_contract_rejects_ambiguity_before_weights(tmp_path, change, error):
    with pytest.raises(ValueError, match=error):
        Inference(manifest_files(tmp_path, **change))


def test_predict_requires_two_channels_and_retains_manifest_order():
    inference = Inference.__new__(Inference)
    inference.features, inference.input_shape = F, (2, 224, 224)
    inference.labels = ["OR", "N", "B", "IR"]
    inference.device, inference.fallback = "cpu", None
    # Unit-only in-memory logits probe; never loaded/displayed as a real model.
    seen = []
    class Probe(torch.nn.Module):
        def forward(self, x):
            seen.append(tuple(x.shape))
            return torch.tensor([[1., 2., 3., 4.]])
    inference.model = Probe()
    result = inference.predict(np.zeros((2,224,224), np.float32))
    assert seen == [(1,2,224,224)] and result["class"] == "IR"
    assert list(result["probabilities"]) == inference.labels
    with pytest.raises(ValueError, match="input tensor"):
        inference.predict(np.zeros((3,224,224), np.float32))


def test_proposed_loader_uses_weights_only_and_rejects_three_channel_weights(tmp_path, monkeypatch):
    import app.inference as mod
    path = manifest_files(tmp_path)
    state = build_model({"model":{"name":"ResNet18-SE","pretrained":False},
                         "data":{"input_type":"gasf_gadf_cwt"},"labels":{"N":0,"B":1,"IR":2,"OR":3}}).state_dict()
    seen = []
    def in_memory_load(*args, **kwargs):
        seen.append(kwargs)
        return state
    monkeypatch.setattr(mod, "digest", lambda p: "0"*64)
    original_is_file=Path.is_file
    monkeypatch.setattr(Path,"is_file",lambda p: True if p.name=="not-written.pth" else original_is_file(p))
    monkeypatch.setattr(mod.torch, "load", in_memory_load)
    with pytest.raises(RuntimeError, match="size mismatch for backbone.conv1.weight"):
        Inference(path)
    assert seen == [{"map_location":"cpu", "weights_only":True}]
    assert not list(tmp_path.glob("*.pth"))


def test_session_routes_same_window_two_channels_only_when_opted_in(tmp_path):
    from app.session import Session
    from app.config import config_hash
    device = load_json(ROOT/"configs/device/legacy_adxl345.json")
    raw = np.sin(np.arange(1024)*.17).astype(np.float32)
    source = tmp_path/"unit.stream"
    source.write_text("".join(f"{i*500},{float(v)},0,0\n" for i,v in enumerate(raw)))
    received = []
    class Probe:
        features = F
        snapshot = {"unit_test_only":True}
        def predict(self, tensor):
            received.append(tensor.copy())
            return {"class":"Normal"}
    for enabled in (False, True):
        s = Session(tmp_path, device, F, source, model=Probe(), experimental=enabled).start()
        assert s.done.wait(10) and s.error is None
        assert s.counts["predicted"] == int(enabled)
        assert s.latest["tensor"].shape == (3,224,224)
    assert len(received) == 1
    np.testing.assert_array_equal(received[0], s.latest["tensor"][[0,2]])
