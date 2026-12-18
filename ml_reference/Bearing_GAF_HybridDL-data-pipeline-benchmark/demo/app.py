"""
Bearing fault diagnosis demo.
Run from project root: python demo/app.py
Requires the project modules: src/evaluate.py, src/models.py, demo/demo_features.py.
"""

import argparse
import uuid
from collections import OrderedDict
import io
import re
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from flask import Flask, jsonify, request, send_file
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate import _torch_load_checkpoint, load_state_dict_flexible, split_checkpoint  # noqa: E402
from demo_features import FeatureExtractor, parse_input_type  # noqa: E402
from models import MODELS as ARCH_REGISTRY  # noqa: E402
from models import build_model  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
DEFAULT_MAX_WINDOWS = 0  # 0 = use every window; UI can set an explicit cap.

with (ROOT / "configs" / "config.yaml").open("r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

DATA_CFG = CFG["data"]
LABELS = CFG.get("labels", {"Normal": 0, "B": 1, "IR": 2, "OR": 3})
CLASS_NAMES = [name for name, idx in sorted(LABELS.items(), key=lambda item: item[1])]
WINDOW = int(DATA_CFG.get("window_size", 1024))
OVERLAP = int(DATA_CFG.get("overlap", 512))
IMAGE_SIZE = int(DATA_CFG.get("image_size", 224))
# Resolve the selected CWT wavelet and its parameter set from the single data.cwt block.
_CWT_CFG = DATA_CFG.get("cwt", {})
_CWT_WAVELET = _CWT_CFG.get("wavelet", "cmor100-1")
_CWT_VARIANT = dict(_CWT_CFG.get("variants", {}).get(_CWT_WAVELET, {}))
FEATURE_CFG = dict(DATA_CFG.get("features", {}))
FEATURE_CFG["sampling_rate"] = int(_CWT_CFG.get("sampling_rate", 12000))
FEATURE_CFG["cwt"] = {"wavelet": _CWT_WAVELET, **_CWT_VARIANT}
TEST_DIR = ROOT / "data" / "test"
MODELS = {}
ANALYSES = OrderedDict()  # id -> normalized windows of recent analyses

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024


class NeedsInfo(ValueError):
    pass


def load_signal(source, filename=""):
    """Load the CWRU Drive-End signal, selecting the MAT key from its record ID."""
    mat = loadmat(source)
    keys = [key for key in mat if key.endswith("_DE_time")]
    if not keys:
        raise KeyError("No *_DE_time channel found in the MAT file.")

    match = re.match(r"(\d+)", Path(filename).stem) if filename else None
    if len(keys) == 1:
        key = keys[0]
    elif match:
        record_id = int(match.group(1))
        expected = f"X{record_id:03d}_DE_time"
        if expected not in keys:
            raise KeyError(f"{Path(filename).name} has several DE channels but not {expected}. Keys found: {keys}")
        key = expected
    else:
        raise ValueError(
            "Several DE channels found and no record ID in the file name. Keep the original CWRU file name."
        )

    signal = np.asarray(mat[key], dtype=np.float64).reshape(-1)
    if signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError("Signal is empty or contains NaN/Inf.")
    return signal, key


def sliding_window(signal, size=WINDOW, overlap=OVERLAP):
    step = size - overlap
    if size <= 0 or overlap < 0 or step <= 0:
        raise ValueError(f"Invalid window/overlap: window={size}, overlap={overlap}.")
    if len(signal) < size:
        return np.empty((0, size), dtype=np.float32)
    view = np.lib.stride_tricks.sliding_window_view(signal, size)[::step]
    return np.ascontiguousarray(view, dtype=np.float32)


def normalize_per_window(windows):
    """Same per-window min-max normalization used by prepare_data.py."""
    windows = np.asarray(windows, dtype=np.float32)
    lo = windows.min(axis=-1, keepdims=True)
    hi = windows.max(axis=-1, keepdims=True)
    den = hi - lo
    out = np.zeros_like(windows, dtype=np.float32)
    np.divide(2.0 * (windows - lo), den, out=out, where=den > 0)
    out -= np.where(den > 0, 1.0, 0.0).astype(np.float32)
    out = np.where(den > 0, out, 0.0)
    return out.astype(np.float32)


def guess_label(rel_path):
    parts = [p.lower() for p in re.split(r"[\\/]+", str(rel_path))]
    if any("normal" in p for p in parts):
        return "Normal"
    for part in parts:
        if part in ("b", "ir", "or"):
            return {"b": "B", "ir": "IR", "or": "OR"}[part]
    match = re.match(r"(ir|or|b)\d", parts[-1])
    return {"b": "B", "ir": "IR", "or": "OR"}[match.group(1)] if match else None


def register_model(name, checkpoint, arch=None, input_type=None):
    state, metadata = split_checkpoint(checkpoint)
    arch = arch or metadata.get("model")
    input_type = input_type or metadata.get("input_type")
    if not arch or not input_type:
        raise NeedsInfo("Checkpoint has no metadata. Select the architecture and input type.")
    if arch not in ARCH_REGISTRY:
        raise ValueError(f"Unsupported architecture: {arch}")
    parse_input_type(input_type)

    num_classes = metadata.get("num_classes")
    if num_classes is not None and int(num_classes) != len(CLASS_NAMES):
        raise ValueError(f"Checkpoint has {num_classes} classes, config has {len(CLASS_NAMES)}.")

    model_cfg = {"model": {"name": arch, "pretrained": False}, "data": {"input_type": input_type}, "labels": LABELS}
    net = build_model(model_cfg)
    load_state_dict_flexible(net, state)
    net.to(DEVICE).eval()

    unique = name
    suffix = 2
    while unique in MODELS:
        unique, suffix = f"{name}_{suffix}", suffix + 1

    MODELS[unique] = {
        "net": net,
        "arch": arch,
        "input_type": input_type,
        "extractor": FeatureExtractor(WINDOW, IMAGE_SIZE, DEVICE, FEATURE_CFG),
        "best_epoch": metadata.get("best_epoch"),
        "best_val_acc": metadata.get("best_val_acc"),
        "metadata": metadata,
    }
    return unique


@app.get("/")
def index():
    return send_file(Path(__file__).with_name("index.html"))


@app.get("/api/options")
def api_options():
    return jsonify(
        archs=sorted(ARCH_REGISTRY),
        input_types=["gasf", "gadf", "cwt", "gasf_gadf", "gasf_gadf_cwt"],
        device=str(DEVICE),
        window=WINDOW,
        overlap=OVERLAP,
        image_size=IMAGE_SIZE,
    )


@app.get("/api/models")
def api_models():
    return jsonify(
        [
            {
                "name": name,
                "arch": item["arch"],
                "input_type": item["input_type"],
                "best_epoch": item["best_epoch"],
                "best_val_acc": item["best_val_acc"],
            }
            for name, item in MODELS.items()
        ]
    )


@app.post("/api/models")
def api_upload_model():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify(error="Select a .pt or .pth checkpoint file."), 400
    try:
        checkpoint = torch.load(io.BytesIO(uploaded.read()), map_location="cpu", weights_only=True)
        name = register_model(
            Path(uploaded.filename).stem,
            checkpoint,
            request.form.get("arch") or None,
            request.form.get("input_type") or None,
        )
        return jsonify(name=name)
    except NeedsInfo as exc:
        return jsonify(error=str(exc), needs_info=True), 422
    except Exception as exc:
        return jsonify(error=f"{type(exc).__name__}: {exc}"), 400


@app.delete("/api/models/<name>")
def api_delete_model(name):
    if MODELS.pop(name, None) is None:
        return jsonify(error="Model not found."), 404
    return jsonify(ok=True)


@app.get("/api/samples")
def api_samples():
    if not TEST_DIR.is_dir():
        return jsonify([])
    items = []
    for path in sorted(TEST_DIR.rglob("*.mat")):
        rel = path.relative_to(TEST_DIR).as_posix()
        items.append({"path": rel, "label": guess_label(rel)})
    return jsonify(items)


def downsample(matrix, step=4):
    return np.round(matrix[::step, ::step], 3).tolist()


@app.get("/api/window")
def api_window():
    try:
        entry = MODELS.get(request.args.get("model"))
        windows = ANALYSES.get(request.args.get("analysis"))
        index = int(request.args.get("index", 0))
        if entry is None or windows is None or not 0 <= index < len(windows):
            return jsonify(error="Analysis expired. Run Analyze again."), 404
        batch = torch.from_numpy(windows[index : index + 1])
        features = entry["extractor"](batch, entry["input_type"])
        return jsonify(
            index=index,
            waveform=np.round(windows[index], 4).tolist(),
            features=[
                {"name": token.upper(), "data": np.round(features[0, i].numpy()[::2, ::2], 3).tolist()}
                for i, token in enumerate(parse_input_type(entry["input_type"]))
            ],
        )
    except Exception as exc:
        app.logger.exception("Window view failed")
        return jsonify(error=f"{type(exc).__name__}: {exc}"), 500


@app.post("/api/predict")
def api_predict():
    try:
        model_name = request.form.get("model")
        if model_name not in MODELS:
            return jsonify(error="Select a valid model before analyzing."), 400
        entry = MODELS[model_name]

        upload = request.files.get("file")
        sample = request.form.get("sample")
        true_label = None
        if upload is not None and upload.filename:
            raw_bytes = upload.read()
            signal, signal_key = load_signal(io.BytesIO(raw_bytes), upload.filename)
            source_name = upload.filename
        elif sample:
            path = (TEST_DIR / sample).resolve()
            if TEST_DIR.resolve() not in path.parents or not path.is_file():
                return jsonify(error="Invalid sample file."), 400
            signal, signal_key = load_signal(str(path), path.name)
            source_name = sample
            true_label = guess_label(sample)
        else:
            return jsonify(error="Select a MAT file or a sample file."), 400

        windows = sliding_window(signal)
        if len(windows) == 0:
            return jsonify(error=f"Signal has only {len(signal)} samples, shorter than window={WINDOW}."), 400

        # Default is ALL windows, matching the window-level evaluation protocol.
        # A cap is allowed only when explicitly requested by the user.
        requested_limit = int(request.form.get("max_windows") or DEFAULT_MAX_WINDOWS)
        if requested_limit < 0:
            return jsonify(error="max_windows must be >= 0 (0 = all windows)."), 400
        original_count = len(windows)
        if requested_limit and original_count > requested_limit:
            indices = np.linspace(0, original_count - 1, requested_limit).round().astype(int)
            windows = windows[indices]

        normalized = normalize_per_window(windows)
        snr_text = request.form.get("snr", "").strip()
        if snr_text not in ("", "clean"):
            return jsonify(error="This demo supports clean signals only."), 400

        all_probabilities = []
        first_features = None
        with torch.inference_mode():
            for start in range(0, len(normalized), BATCH_SIZE):
                batch = torch.from_numpy(normalized[start : start + BATCH_SIZE])
                features = entry["extractor"](batch, entry["input_type"]).to(DEVICE)
                logits = entry["net"](features)
                all_probabilities.append(torch.softmax(logits, dim=1).cpu())

                if first_features is None:
                    first_features = features[0].detach().cpu().numpy()

        probabilities = torch.cat(all_probabilities).numpy()
        analysis_id = uuid.uuid4().hex[:8]
        ANALYSES[analysis_id] = normalized
        while len(ANALYSES) > 8:
            ANALYSES.popitem(last=False)
        n_buckets = min(1200, len(signal) // 2)
        trimmed = signal[: len(signal) // n_buckets * n_buckets].reshape(n_buckets, -1)
        overview = {"min": np.round(trimmed.min(axis=1), 4).tolist(), "max": np.round(trimmed.max(axis=1), 4).tolist()}
        predictions = probabilities.argmax(axis=1)
        votes = np.bincount(predictions, minlength=len(CLASS_NAMES))
        final_index = int(votes.argmax())
        mean_probs = probabilities.mean(axis=0)

        # Confidence is deliberately separated into mean class probability and
        # vote share; they are different statistics.
        return jsonify(
            analysis_id=analysis_id,
            overview=overview,
            window_probabilities=np.round(probabilities, 4).tolist(),
            class_names=CLASS_NAMES,
            input_type=entry["input_type"],
            source=source_name,
            signal_key=signal_key,
            n_signal_samples=int(len(signal)),
            n_windows=int(len(normalized)),
            total_windows=int(original_count),
            sampled=bool(len(normalized) != original_count),
            window_size=WINDOW,
            overlap=OVERLAP,
            label=CLASS_NAMES[final_index],
            true_label=true_label,
            correct=(CLASS_NAMES[final_index] == true_label) if true_label else None,
            vote_share=float(votes[final_index] / votes.sum()),
            mean_probabilities={c: float(mean_probs[i]) for i, c in enumerate(CLASS_NAMES)},
            votes={c: int(votes[i]) for i, c in enumerate(CLASS_NAMES)},
            window_predictions=[CLASS_NAMES[int(i)] for i in predictions],
            waveform=np.round(normalized[0], 4).tolist(),
            features=[
                {"name": token.upper(), "data": downsample(first_features[i])}
                for i, token in enumerate(parse_input_type(entry["input_type"]))
            ],
        )
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify(error=f"{type(exc).__name__}: {exc}"), 500


def load_startup_models(paths, model_name=None, input_type=None):
    for item in paths:
        path = Path(item)
        candidates = sorted([*path.glob("*.pt"), *path.glob("*.pth")]) if path.is_dir() else [path]
        for checkpoint_path in candidates:
            try:
                checkpoint = _torch_load_checkpoint(checkpoint_path, "cpu")
                name = register_model(checkpoint_path.stem, checkpoint, model_name, input_type)
                print(
                    f"[loaded] {checkpoint_path.name} -> {name} | {MODELS[name]['arch']} | {MODELS[name]['input_type']}"
                )
            except Exception as exc:
                print(f"[skip] {checkpoint_path}: {exc}")


def main():
    global TEST_DIR
    parser = argparse.ArgumentParser(description="CWRU bearing fault diagnosis demo")
    parser.add_argument("--checkpoint", nargs="*", default=[])
    parser.add_argument("--model", default=None, help="Architecture for a plain state_dict")
    parser.add_argument("--input-type", default=None, help="Input type for a plain state_dict")
    parser.add_argument("--test-dir", default=str(ROOT / "data" / "test"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    TEST_DIR = Path(args.test_dir)
    load_startup_models(args.checkpoint, args.model, args.input_type)
    print(f"Device: {DEVICE} | models: {len(MODELS)}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
