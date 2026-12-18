"""
CWRU Bearing Data Preparation Pipeline (Optimized: Batched CWT/GAF + Multiprocessing)

TRAIN / VAL (data.raw_path) are built according to `split.mode`:
  - file_level   : split FILES into train/val first, then apply the sliding window.
  - window_level : apply the sliding window to ALL files first, then randomly split the
                   windows into train/val (stratified per class).
TEST (data.test_path) is always kept as separate files, evaluated across clean, AWGN,
and non-stationary noise conditions.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import logging
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pywt
import torch
import torch.nn.functional as F
import yaml
from scipy.io import loadmat

from data_ready import (
    ALL_STAGES,
    STAGES,
    clear_ready,
    prep_seed,
    stamp_ready,
    train_noise_cfg,
    train_noise_prefix,
    train_noise_seed,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SIGNAL_KEYS = {"DE": "_DE_time", "FE": "_FE_time"}
VALID_SPLIT_MODES = ("file_level", "window_level")
_PAA_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}


def load_config(config_path: Path) -> dict:
    """Load configuration from a YAML file."""
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def add_awgn(window: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add Additive White Gaussian Noise (AWGN) with constant SNR over the whole window."""
    raw = np.asarray(window, dtype=np.float64)
    p_x = np.mean(raw**2, axis=-1, keepdims=True)
    snr_linear = 10.0 ** (snr_db / 10.0)
    sigma = np.sqrt(np.divide(p_x, snr_linear, where=snr_linear > 0))
    noise = rng.normal(loc=0.0, scale=sigma, size=raw.shape)
    return (raw + noise).astype(np.float32)


def add_awgn_per_window(windows: np.ndarray, snr_db: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """AWGN with one SNR (dB) per window: windows [N, L], snr_db [N]."""
    raw = np.asarray(windows, dtype=np.float64)
    snr = np.asarray(snr_db, dtype=np.float64).reshape(-1, 1)
    if raw.ndim != 2 or len(snr) != len(raw):
        raise ValueError(f"Expected windows [N, L] and snr_db [N], got {raw.shape} and {np.shape(snr_db)}")
    p_x = np.mean(raw**2, axis=-1, keepdims=True)
    sigma = np.sqrt(p_x / 10.0 ** (snr / 10.0))
    return (raw + rng.standard_normal(raw.shape) * sigma).astype(np.float32)


def add_nonstationary_noise(
    window: np.ndarray, snr_base_db: float, rng: np.random.Generator, delta_db: float = 5.0
) -> np.ndarray:
    """Add non-stationary Gaussian noise with time-varying SNR across each window."""
    raw = np.asarray(window, dtype=np.float64)
    length = raw.shape[-1]
    t = np.arange(length, dtype=np.float64)
    snr_t = snr_base_db + delta_db * np.sin(2.0 * np.pi * t / length)
    p_x = np.mean(raw**2, axis=-1, keepdims=True)
    sigma_t = np.sqrt(p_x / 10.0 ** (snr_t / 10.0))
    noise = rng.normal(loc=0.0, scale=1.0, size=raw.shape) * sigma_t
    return (raw + noise).astype(np.float32)


def load_signal(file_path: Path, source: str) -> np.ndarray:
    """Extract the specified vibration signal ('DE' or 'FE') from a CWRU MATLAB (.mat) file."""
    if source not in SIGNAL_KEYS:
        raise ValueError(f"Invalid signal source: {source}. Must be 'DE' or 'FE'.")
    mat_data = loadmat(file_path)
    suffix = SIGNAL_KEYS[source]
    candidate_keys = [key for key in mat_data if key.endswith(suffix)]
    if not candidate_keys:
        raise KeyError(f"Signal source '{source}' not found in {file_path}")
    if len(candidate_keys) == 1:
        signal_key = candidate_keys[0]
    else:
        match = re.match("(\\d+)", file_path.stem)
        if match is None:
            raise ValueError(f"Unable to parse record ID from filename: {file_path}")
        file_id = int(match.group(1))
        expected_key = f"X{file_id:03d}{suffix}"
        if expected_key in candidate_keys:
            signal_key = expected_key
        else:
            candidate_ids = []
            for key in candidate_keys:
                id_match = re.match("X(\\d+)_", key)
                if id_match:
                    candidate_ids.append((abs(int(id_match.group(1)) - file_id), key))
            if not candidate_ids:
                raise KeyError(f"Could not identify target signal key in {file_path}")
            candidate_ids.sort(key=lambda item: item[0])
            if len(candidate_ids) > 1 and candidate_ids[0][0] == candidate_ids[1][0]:
                raise ValueError(f"Ambiguous signal keys in {file_path}")
            signal_key = candidate_ids[0][1]
    signal = np.asarray(mat_data[signal_key], dtype=np.float64).reshape(-1)
    if signal.size == 0:
        raise ValueError(f"Empty signal found in {file_path}")
    if not np.isfinite(signal).all():
        raise ValueError(f"Signal contains NaN or Inf values: {file_path}")
    return signal


def build_metadata(normal_dir: Path, fault_dir: Path, label_map: Dict[str, int]) -> pd.DataFrame:
    """Scan directories and assemble a metadata DataFrame mapping files to labels."""
    rows = []
    for file_path in sorted(normal_dir.rglob("*.mat")):
        rows.append({"sample_id": file_path.stem, "source_path": str(file_path.resolve()), "fault_type": "Normal"})
    for file_path in sorted(fault_dir.rglob("*.mat")):
        fault_type = next((label for label in ("B", "IR", "OR") if label in file_path.parts), None)
        if fault_type is None:
            continue
        rows.append({"sample_id": file_path.stem, "source_path": str(file_path.resolve()), "fault_type": fault_type})
    if not rows:
        raise ValueError(f"No .mat files found in {normal_dir} or {fault_dir}")
    df = pd.DataFrame(rows)
    df["label"] = df["fault_type"].map(label_map)
    if df["label"].isna().any():
        unknown = df.loc[df["label"].isna(), "fault_type"].unique()
        raise ValueError(f"Found undeclared labels: {unknown}")
    df["label"] = df["label"].astype(np.int64)
    if df["source_path"].duplicated().any():
        raise ValueError("Metadata contains duplicate file paths.")
    return df.reset_index(drop=True)


def split_train_val_files(
    metadata_df: pd.DataFrame, split_config: Dict[str, List[int]], seed: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """[file_level] Split files into train and validation subsets BEFORE segmentation."""
    train_parts = []
    val_parts = []
    configured_labels = set(split_config)
    actual_labels = set(metadata_df["fault_type"])
    if configured_labels != actual_labels:
        raise ValueError(
            f"Labels mismatch between config and metadata: Missing: {actual_labels - configured_labels}, Extra: {configured_labels - actual_labels}"
        )
    rng = np.random.default_rng(seed)
    for fault_type, counts in split_config.items():
        n_train, n_val = counts
        class_df = metadata_df[metadata_df["fault_type"] == fault_type].copy()
        expected = n_train + n_val
        if len(class_df) != expected:
            raise ValueError(
                f"Class '{fault_type}': expected {expected} files (train={n_train}, val={n_val}), but found {len(class_df)} files."
            )
        indices = rng.permutation(len(class_df))
        train_parts.append(class_df.iloc[indices[:n_train]])
        val_parts.append(class_df.iloc[indices[n_train:]])
    return (pd.concat(train_parts, ignore_index=True), pd.concat(val_parts, ignore_index=True))


def stratified_window_split(labels: np.ndarray, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """[window_level] Randomly split WINDOWS into train/val, stratified per class."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"split.window_level.val_ratio must be in (0, 1), got {val_ratio}")
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        if len(idx) < 2:
            raise ValueError(f"Class {cls} has fewer than 2 windows; cannot split into train/val.")
        rng.shuffle(idx)
        n_val = min(max(1, int(round(len(idx) * val_ratio))), len(idx) - 1)
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    return np.sort(np.concatenate(train_idx)), np.sort(np.concatenate(val_idx))


def validate_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """[file_level] Ensure strict isolation across train, validation, and test files."""
    for col, label in (("source_path", "File"), ("sample_id", "sample_id")):
        tr, va, te = set(train_df[col]), set(val_df[col]), set(test_df[col])
        if tr & va:
            raise ValueError(f"Leakage detected: {label} overlap between train and val.")
        if tr & te:
            raise ValueError(f"Leakage detected: {label} overlap between train and test.")
        if va & te:
            raise ValueError(f"Leakage detected: {label} overlap between val and test.")


def validate_train_val_vs_test(train_val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """[window_level] The (pooled) train/val files must not share any file with the test files."""
    if set(train_val_df["source_path"]) & set(test_df["source_path"]):
        raise ValueError("Leakage detected: File overlap between train/val files and test files.")
    if set(train_val_df["sample_id"]) & set(test_df["sample_id"]):
        raise ValueError("Leakage detected: sample_id overlap between train/val files and test files.")


def normalize_per_window(windows: np.ndarray) -> np.ndarray:
    """Independently normalize each window to [-1, 1]."""
    windows = np.asarray(windows, dtype=np.float32)
    if windows.ndim == 1:
        windows = windows.reshape(1, -1)
    window_min = windows.min(axis=-1, keepdims=True)
    window_max = windows.max(axis=-1, keepdims=True)
    denominator = window_max - window_min
    normalized = np.zeros_like(windows, dtype=np.float32)
    np.divide(2.0 * (windows - window_min), denominator, out=normalized, where=denominator > 0)
    normalized -= np.where(denominator > 0, 1.0, 0.0).astype(np.float32)
    normalized = np.where(denominator > 0, normalized, 0.0)
    return normalized.astype(np.float32)


def sliding_window(signal: np.ndarray, window_size: int, overlap: int) -> np.ndarray:
    """Segment a 1D signal into sliding windows with specified overlap."""
    step = window_size - overlap
    if step <= 0:
        raise ValueError("overlap must be strictly less than window_size.")
    if len(signal) < window_size:
        return np.empty((0, window_size), dtype=signal.dtype)
    view = np.lib.stride_tricks.sliding_window_view(signal, window_size)[::step]
    return np.ascontiguousarray(view, dtype=signal.dtype)


def _get_paa_matrix(window_size: int, image_size: int, device: torch.device) -> torch.Tensor:
    """Cached Piecewise Aggregate Approximation matrix matching pyts exactly."""
    key = (window_size, image_size, str(device))
    if key not in _PAA_CACHE:
        bounds = np.linspace(0, window_size, image_size + 1).astype(np.int64)
        mat = np.zeros((window_size, image_size), dtype=np.float64)
        for j in range(image_size):
            mat[bounds[j] : bounds[j + 1], j] = 1.0 / (bounds[j + 1] - bounds[j])
        _PAA_CACHE[key] = torch.from_numpy(mat).float().to(device)
    return _PAA_CACHE[key]


@torch.no_grad()
def create_gaf(windows: np.ndarray, image_size: int = 224, device: Optional[torch.device] = None) -> np.ndarray:
    """Vectorized 2-channel GAF [B, 2, H, W] (Channel 0 = GASF, Channel 1 = GADF)."""
    dev = device or torch.device("cpu")
    x = torch.from_numpy(np.asarray(windows, dtype=np.float32)).to(dev)
    paa_mat = _get_paa_matrix(x.shape[1], image_size, dev)
    cos = (x @ paa_mat).clamp_(-1.0, 1.0)
    sin = (1.0 - cos * cos).clamp_min_(0.0).sqrt_()
    gasf = cos[:, :, None] * cos[:, None, :] - sin[:, :, None] * sin[:, None, :]
    gadf = sin[:, :, None] * cos[:, None, :] - cos[:, :, None] * sin[:, None, :]
    return torch.stack([gasf, gadf], dim=1).cpu().numpy().astype(np.float32)


def build_cwt_scales(variant_cfg: dict) -> np.ndarray:
    """Build a scale vector from one named CWT variant in config.yaml."""
    count = int(variant_cfg["scales"])
    low = float(variant_cfg["min_scale"])
    high = float(variant_cfg["max_scale"])
    spacing = str(variant_cfg.get("scale_spacing", "linear")).lower()
    if count < 1 or low <= 0 or high < low:
        raise ValueError(f"Invalid CWT scale settings: {variant_cfg}")
    if spacing == "linear":
        return np.linspace(low, high, count, dtype=np.float32)
    if spacing == "geometric":
        return np.geomspace(low, high, count).astype(np.float32)
    raise ValueError("CWT scale_spacing must be 'linear' or 'geometric'.")


def resolve_cwt_variants(cwt_cfg: dict) -> dict:
    """Return all configured CWT variants, validating the selected wavelet."""
    variants = cwt_cfg.get("variants", {})
    if not variants:
        raise ValueError("data.cwt.variants must define at least one CWT wavelet.")
    selected = cwt_cfg.get("wavelet")
    if selected not in variants:
        raise ValueError(
            f"Selected data.cwt.wavelet='{selected}' is not defined in data.cwt.variants. Available: {list(variants)}"
        )
    resolved = {}
    for wavelet, params in variants.items():
        cfg = dict(params)
        cfg["wavelet"] = wavelet
        cfg["sampling_rate"] = int(cwt_cfg.get("sampling_rate", 12000))
        cfg["scales_array"] = build_cwt_scales(cfg)
        cfg["method"] = str(cfg.get("method", "fft")).lower()
        if cfg["method"] not in {"conv", "fft"}:
            raise ValueError(f"Unsupported CWT method '{cfg['method']}' for {wavelet}.")
        resolved[wavelet] = cfg
    return resolved


def cwt_file_suffix(wavelet: str) -> str:
    """Stable filename suffix for a CWT wavelet, e.g. cwt_cmor1.5-1.0.npy."""
    return f"cwt_{wavelet}.npy"


@torch.no_grad()
def create_cwt(
    windows: np.ndarray, variant_cfg: dict, image_size: int = 224, device: Optional[torch.device] = None
) -> np.ndarray:
    """Batched CWT transform [B, 1, image_size, image_size]."""
    dev = device or torch.device("cpu")
    w_batch = np.asarray(windows, dtype=np.float32)
    if w_batch.ndim == 1:
        w_batch = w_batch.reshape(1, -1)

    coeffs, _ = pywt.cwt(
        w_batch,
        variant_cfg["scales_array"],
        variant_cfg["wavelet"],
        sampling_period=1.0 / float(variant_cfg["sampling_rate"]),
        method=variant_cfg["method"],
        axis=-1,
    )  # [scales, B, win]

    mag = torch.from_numpy(np.abs(coeffs).astype(np.float32)).to(dev)
    mag = mag.permute(1, 0, 2).unsqueeze(1)  # [B, 1, scales, win]
    resized = F.interpolate(mag, size=(image_size, image_size), mode="bilinear", align_corners=False)

    lo = resized.amin(dim=(2, 3), keepdim=True)
    hi = resized.amax(dim=(2, 3), keepdim=True)
    norm_mode = variant_cfg.get("normalization", "minmax")
    if norm_mode == "minmax":
        normalized = 2.0 * (resized - lo) / (hi - lo).clamp_min(1e-8) - 1.0
    elif norm_mode == "max":
        normalized = 2.0 * resized / hi.clamp_min(1e-8) - 1.0
    else:
        raise ValueError("CWT normalization must be 'minmax' or 'max'.")

    normalized = torch.where(hi > lo, normalized, torch.zeros_like(resized))
    return normalized.cpu().numpy().astype(np.float32)


def compute_cwt_scalogram(
    window: np.ndarray,
    wavelet: str,
    scales: np.ndarray,
    sampling_rate: int = 12000,
    image_size: int = 224,
    method: str = "fft",
    normalization: str = "minmax",
) -> np.ndarray:
    """Single-window wrapper kept for backward compatibility (e.g. scripts/compare_features.py)."""
    variant_cfg = {
        "wavelet": wavelet,
        "scales_array": np.asarray(scales, dtype=np.float32),
        "sampling_rate": sampling_rate,
        "method": method,
        "normalization": normalization,
    }
    return create_cwt(np.asarray(window, dtype=np.float32).reshape(1, -1), variant_cfg, image_size=image_size)[0]


def create_memmap(output_path: Path, shape: tuple, dtype) -> np.memmap:
    """Create or open a memory-mapped numpy array on disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(output_path, mode="w+", dtype=dtype, shape=shape)


def extract_all_raw_windows(
    split_df: pd.DataFrame, source: str, window_size: int, overlap: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply the sliding window to every file of `split_df`; return (raw_windows, labels)."""
    all_windows = []
    all_labels = []
    for _, row in split_df.iterrows():
        signal = load_signal(Path(row["source_path"]), source)
        raw_windows = sliding_window(signal, window_size, overlap)
        if len(raw_windows) == 0:
            continue
        label = int(row["label"])
        all_windows.append(raw_windows.astype(np.float32))
        all_labels.append(np.full(len(raw_windows), fill_value=label, dtype=np.int64))
    if not all_windows:
        raise RuntimeError("No raw windows extracted.")
    return (np.concatenate(all_windows, axis=0), np.concatenate(all_labels, axis=0))


def write_representations(
    norm_windows: np.ndarray,
    labels: np.ndarray,
    gaf_output_path: Path,
    labels_output_path: Path,
    image_size: int,
    batch_size: int,
    cwt_output_paths: Dict[str, Path],
    cwt_variants: dict,
    device: Optional[torch.device] = None,
) -> None:
    """Save GAF plus every configured CWT variant for the same normalized windows."""
    total_windows = len(norm_windows)
    if total_windows == 0:
        raise RuntimeError("No windows to write.")
    gaf_out = create_memmap(gaf_output_path, (total_windows, 2, image_size, image_size), np.float32)
    labels_out = create_memmap(labels_output_path, (total_windows,), np.int64)
    cwt_outputs = {
        wavelet: create_memmap(path, (total_windows, 1, image_size, image_size), np.float32)
        for wavelet, path in cwt_output_paths.items()
    }

    for start in range(0, total_windows, batch_size):
        batch = norm_windows[start : start + batch_size]
        end = start + len(batch)
        gaf_out[start:end] = create_gaf(batch, image_size=image_size, device=device)
        labels_out[start:end] = labels[start:end]
        for wavelet, cwt_out in cwt_outputs.items():
            cwt_out[start:end] = create_cwt(batch, cwt_variants[wavelet], image_size=image_size, device=device)

    gaf_out.flush()
    labels_out.flush()
    for output in cwt_outputs.values():
        output.flush()
    del gaf_out, labels_out, cwt_outputs


def save_windows(path: Path, norm_windows: np.ndarray) -> None:
    """Save normalized 1-D windows [N, window] (float32, in [-1, 1])."""
    np.save(path, np.ascontiguousarray(norm_windows, dtype=np.float32))


def save_split_metadata(output_dir: Path, **frames: pd.DataFrame) -> None:
    """Save metadata CSV files (file lists) for reproducibility."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)


def save_preprocessing_info(
    output_path: Path,
    source: str,
    split_mode: str,
    split_details: dict,
    window_size: int,
    overlap: int,
    image_size: int,
    snr_db_list: List[float],
    nonstationary_cfg: dict,
    cwt_cfg: Optional[dict] = None,
) -> None:
    """Save preprocessing parameters to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    info = {
        "signal_source": source,
        "normalization": "per_window_min_max",
        "output_range": [-1.0, 1.0],
        "constant_window_value": 0.0,
        "window_size": window_size,
        "overlap": overlap,
        "image_size": image_size,
        "split_mode": split_mode,
        "split_details": split_details,
        "cwt_config": cwt_cfg or {},
        "test_eval_protocol": {"awgn_snr_db_list": snr_db_list, "nonstationary_noise": nonstationary_cfg},
    }
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(info, file, indent=4)


def build_train_val_windows(
    train_val_df: pd.DataFrame, source: str, split_mode: str, split_cfg: dict, window_size: int, overlap: int, seed: int
):
    """Build raw (un-normalized) train/val windows according to `split_mode`."""
    if split_mode == "file_level":
        train_df, val_df = split_train_val_files(train_val_df, split_cfg["file_level"][source], seed)
        tr_w, tr_l = extract_all_raw_windows(train_df, source, window_size, overlap)
        va_w, va_l = extract_all_raw_windows(val_df, source, window_size, overlap)
        details = {"train_files": len(train_df), "val_files": len(val_df)}
        return tr_w, tr_l, va_w, va_l, details, {"train_files": train_df, "val_files": val_df}
    all_w, all_l = extract_all_raw_windows(train_val_df, source, window_size, overlap)
    val_ratio = float(split_cfg.get("window_level", {}).get("val_ratio", 0.2))
    tr_idx, va_idx = stratified_window_split(all_l, val_ratio, seed)
    details = {
        "pooled_files": len(train_val_df),
        "pooled_windows": int(len(all_w)),
        "val_ratio": val_ratio,
        "seed": seed,
    }
    return all_w[tr_idx], all_l[tr_idx], all_w[va_idx], all_l[va_idx], details, {"train_val_files": train_val_df}


def _prepare_valnoise(
    source, split_mode, split_cfg, train_val_df, mode_output, window_size, overlap, image_size,
    gaf_batch_size, seed, config, cwt_variants, device,
) -> None:
    """Noisy VALIDATION sets (model selection only): val_<cond>_{gaf,win,labels,cwt_<wavelet>}.npy.

    The clean validation set (val_*.npy) is written by the trainval stage. Here the raw validation windows
    are rebuilt with the same split + seed, AWGN is added BEFORE per-window normalisation, and the noise
    seed differs from the test noise (see src/val_noise.py)."""
    from val_noise import make_noisy_val_windows, val_conditions

    logger.info("Building noisy VALIDATION sets (%s)...", split_mode)
    mode_output.mkdir(parents=True, exist_ok=True)
    if split_mode == "file_level":
        _, val_df = split_train_val_files(train_val_df, split_cfg["file_level"][source], seed)
        raw_val, val_labels = extract_all_raw_windows(val_df, source, window_size, overlap)
    else:
        _, _, raw_val, val_labels, _, _ = build_train_val_windows(
            train_val_df, source, split_mode, split_cfg, window_size, overlap, seed
        )
    clean_labels_path = mode_output / "val_labels.npy"
    if clean_labels_path.exists() and not np.array_equal(np.load(clean_labels_path, mmap_mode="r"), val_labels):
        raise RuntimeError(
            f"Rebuilt validation windows do not match {clean_labels_path}. Re-run the trainval stage "
            f"(python src/prepare_data.py) so clean and noisy validation sets come from the same split."
        )
    logger.info("Validation windows: %d | class counts: %s", len(val_labels), dict(zip(*np.unique(val_labels, return_counts=True))))

    for cond_name, kind, _ in val_conditions(config):
        if kind is None:  # clean validation already exists
            continue
        logger.info("Generating validation condition %s...", cond_name)
        noisy = make_noisy_val_windows(raw_val, config, cond_name)
        norm_windows = normalize_per_window(noisy)
        prefix = f"val_{cond_name}"
        cwt_paths = {wavelet: mode_output / f"{prefix}_{cwt_file_suffix(wavelet)}" for wavelet in cwt_variants}
        write_representations(
            norm_windows,
            val_labels,
            mode_output / f"{prefix}_gaf.npy",
            mode_output / f"{prefix}_labels.npy",
            image_size,
            gaf_batch_size,
            cwt_paths,
            cwt_variants,
            device=device,
        )
        save_windows(mode_output / f"{prefix}_win.npy", norm_windows)


def _prepare_trainnoise(
    source, split_mode, split_cfg, train_val_df, mode_output, window_size, overlap, image_size,
    gaf_batch_size, seed, config, cwt_variants, device,
) -> None:
    """AWGN copies of the TRAIN set for signal-level noise augmentation (training.augmentation.signal_awgn).

    The raw train windows are rebuilt with the same split + seed as the trainval stage. For copy k every window gets
    AWGN at its own SNR ~ U(snr_db_range), added BEFORE per-window normalisation (exactly like the Val/Test noise,
    but with a different seed). Saved per copy: train_awgn<k>_{win,labels,snr}.npy + the CWT of the SELECTED wavelet
    (GAF is computed on the fly from the windows, so no GAF file is written)."""
    noise_cfg = train_noise_cfg(config)
    if noise_cfg is None:
        raise ValueError("Stage 'trainnoise' needs training.augmentation.signal_awgn.enabled: true.")
    wavelet = config["data"]["cwt"]["wavelet"]
    low, high = noise_cfg["snr_db_range"]
    logger.info(
        "Building %d AWGN copies of the TRAIN set (%s) | SNR ~ U[%g, %g] dB per window | CWT %s...",
        noise_cfg["copies"], split_mode, low, high, wavelet,
    )
    mode_output.mkdir(parents=True, exist_ok=True)
    if split_mode == "file_level":
        train_df, _ = split_train_val_files(train_val_df, split_cfg["file_level"][source], seed)
        raw_train, train_labels = extract_all_raw_windows(train_df, source, window_size, overlap)
    else:
        raw_train, train_labels, _, _, _, _ = build_train_val_windows(
            train_val_df, source, split_mode, split_cfg, window_size, overlap, seed
        )
    clean_labels_path = mode_output / "train_labels.npy"
    if not clean_labels_path.exists() or not np.array_equal(np.load(clean_labels_path, mmap_mode="r"), train_labels):
        raise RuntimeError(
            f"Rebuilt train windows do not match {clean_labels_path}. Re-run the trainval stage "
            f"(python src/prepare_data.py) so the clean and noisy train sets come from the same split."
        )
    for k in range(noise_cfg["copies"]):
        prefix = train_noise_prefix(k)
        rng = np.random.default_rng([train_noise_seed(config), k])
        snr = rng.uniform(low, high, size=len(raw_train))
        norm_windows = normalize_per_window(add_awgn_per_window(raw_train, snr, rng))
        cwt_out = create_memmap(
            mode_output / f"{prefix}_{cwt_file_suffix(wavelet)}", (len(norm_windows), 1, image_size, image_size), np.float32
        )
        for start in range(0, len(norm_windows), gaf_batch_size):
            batch = norm_windows[start : start + gaf_batch_size]
            cwt_out[start : start + len(batch)] = create_cwt(batch, cwt_variants[wavelet], image_size=image_size, device=device)
        cwt_out.flush()
        del cwt_out
        save_windows(mode_output / f"{prefix}_win.npy", norm_windows)
        np.save(mode_output / f"{prefix}_labels.npy", train_labels.astype(np.int64))
        np.save(mode_output / f"{prefix}_snr.npy", snr.astype(np.float32))
        logger.info("Train AWGN copy %d: %d windows | SNR mean %.2f dB", k, len(norm_windows), float(snr.mean()))


def _process_test_condition_worker(task: dict) -> str:
    """Worker function executed in separate CPU processes for parallel test generation."""
    torch.set_num_threads(1)  # prevent OpenMP thread oversubscription across processes
    cond_name = task["cond_name"]
    kind = task["kind"]
    value = task["value"]
    delta = task["delta"]
    seed = task["seed"]
    idx = task["idx"]
    raw_test_windows = task["raw_test_windows"]
    test_labels = task["test_labels"]
    source_output = Path(task["source_output"])
    image_size = task["image_size"]
    batch_size = task["batch_size"]
    cwt_variants = task["cwt_variants"]

    rng = np.random.default_rng([seed, idx])
    if kind == "awgn":
        windows = add_awgn(raw_test_windows, snr_db=value, rng=rng)
    elif kind == "nonstat":
        windows = add_nonstationary_noise(raw_test_windows, snr_base_db=value, rng=rng, delta_db=delta)
    else:
        windows = raw_test_windows

    norm_windows = normalize_per_window(windows)
    gaf_path = source_output / f"test_{cond_name}_gaf.npy"
    lab_path = source_output / f"test_{cond_name}_labels.npy"
    win_path = source_output / f"test_{cond_name}_win.npy"
    cwt_paths = {wavelet: source_output / f"test_{cond_name}_{cwt_file_suffix(wavelet)}" for wavelet in cwt_variants}

    write_representations(
        norm_windows,
        test_labels,
        gaf_path,
        lab_path,
        image_size,
        batch_size,
        cwt_paths,
        cwt_variants,
        device=torch.device("cpu"),
    )
    save_windows(win_path, norm_windows)
    return cond_name


def _test_conditions(snr_db_list, nonstat_cfg):
    """(name, kind, value) of every test condition, in a fixed order (the index seeds the noise)."""
    conditions = [("clean", None, None)]
    conditions += [(f"snr_{snr_db}", "awgn", float(snr_db)) for snr_db in snr_db_list]
    if nonstat_cfg.get("enabled", True):
        base_snr = float(nonstat_cfg.get("snr_base_db", -8))
        int_base_snr = int(base_snr) if base_snr.is_integer() else base_snr
        conditions.append((f"nonstat_{int_base_snr}", "nonstat", base_snr))
    return conditions


def _prepare_trainval(
    source, split_mode, split_cfg, train_val_df, test_df, mode_output, window_size, overlap, image_size,
    gaf_batch_size, seed, snr_db_list, nonstat_cfg, cwt_cfg, cwt_variants, device,
) -> None:
    logger.info("Building TRAIN/VAL (%s)...", split_mode)
    mode_output.mkdir(parents=True, exist_ok=True)
    tr_w, tr_l, va_w, va_l, details, frames = build_train_val_windows(
        train_val_df, source, split_mode, split_cfg, window_size, overlap, seed
    )
    if split_mode == "file_level":
        validate_splits(frames["train_files"], frames["val_files"], test_df)
    logger.info(
        "Windows -> Train: %d | Val: %d | class counts train: %s | val: %s",
        len(tr_w),
        len(va_w),
        dict(zip(*np.unique(tr_l, return_counts=True))),
        dict(zip(*np.unique(va_l, return_counts=True))),
    )
    save_preprocessing_info(
        mode_output / "preprocessing.json",
        source,
        split_mode,
        details,
        window_size,
        overlap,
        image_size,
        snr_db_list,
        nonstat_cfg,
        cwt_cfg,
    )
    save_split_metadata(mode_output, test_files=test_df, **frames)

    for split_name, windows, labels in (("train", tr_w, tr_l), ("val", va_w, va_l)):
        logger.info("Generating clean %s set...", split_name)
        norm_windows = normalize_per_window(windows)
        cwt_paths = {wavelet: mode_output / f"{split_name}_{cwt_file_suffix(wavelet)}" for wavelet in cwt_variants}
        write_representations(
            norm_windows,
            labels,
            mode_output / f"{split_name}_gaf.npy",
            mode_output / f"{split_name}_labels.npy",
            image_size,
            gaf_batch_size,
            cwt_paths,
            cwt_variants,
            device=device,
        )
        save_windows(mode_output / f"{split_name}_win.npy", norm_windows)


def _prepare_test(
    source, test_df, source_output, window_size, overlap, image_size, gaf_batch_size, seed, snr_db_list,
    nonstat_cfg, cwt_cfg, cwt_variants, regen_test, n_workers,
) -> None:
    source_output.mkdir(parents=True, exist_ok=True)
    conditions = _test_conditions(snr_db_list, nonstat_cfg)
    delta = float(nonstat_cfg.get("delta_db", 5))

    cwt_preprocess_cfg = {
        "sampling_rate": cwt_cfg.get("sampling_rate", 12000),
        "variants": cwt_cfg.get("variants", {}),
    }
    test_params = {
        "window_size": window_size,
        "overlap": overlap,
        "image_size": image_size,
        "seed": seed,
        "cwt": cwt_preprocess_cfg,
    }
    test_info_path = source_output / "test_preprocessing.json"
    if test_info_path.exists():
        with test_info_path.open("r", encoding="utf-8") as f:
            if json.load(f) != test_params:
                logger.warning("Test preprocessing parameters changed since the last run -> rebuilding all test sets.")
                regen_test = True
    elif any((source_output / f"test_{c[0]}_gaf.npy").exists() for c in conditions):
        logger.warning(
            "Found test files without test_preprocessing.json (older pipeline); reusing them. Use --regen-test to rebuild."
        )

    pending_conditions = []
    for idx, (cond_name, kind, value) in enumerate(conditions):
        gaf_path = source_output / f"test_{cond_name}_gaf.npy"
        lab_path = source_output / f"test_{cond_name}_labels.npy"
        cwt_paths = {
            wavelet: source_output / f"test_{cond_name}_{cwt_file_suffix(wavelet)}" for wavelet in cwt_variants
        }
        win_path = source_output / f"test_{cond_name}_win.npy"
        needed = [gaf_path, lab_path, win_path, *cwt_paths.values()]
        if not regen_test and all(p.exists() for p in needed):
            logger.info("Test condition %s: files exist, reusing (use --regen-test to rebuild).", cond_name)
        else:
            pending_conditions.append((idx, cond_name, kind, value))

    if pending_conditions:
        logger.info("Extracting raw test windows for %s from separate test files...", source)
        raw_test_windows, test_labels = extract_all_raw_windows(test_df, source, window_size, overlap)
        logger.info(
            "Total test windows extracted: %d | Running %d test conditions across %d workers...",
            len(raw_test_windows),
            len(pending_conditions),
            min(n_workers, len(pending_conditions)),
        )

        tasks = [
            {
                "idx": idx,
                "cond_name": cond_name,
                "kind": kind,
                "value": value,
                "delta": delta,
                "seed": seed,
                "raw_test_windows": raw_test_windows,
                "test_labels": test_labels,
                "source_output": str(source_output),
                "image_size": image_size,
                "batch_size": gaf_batch_size,
                "cwt_variants": cwt_variants,
            }
            for idx, cond_name, kind, value in pending_conditions
        ]

        workers_to_use = min(n_workers, len(tasks))
        if workers_to_use == 1:
            for t in tasks:
                done_name = _process_test_condition_worker(t)
                logger.info("Completed test condition: %s", done_name)
        else:
            with ProcessPoolExecutor(max_workers=workers_to_use) as executor:
                futures = {executor.submit(_process_test_condition_worker, t): t["cond_name"] for t in tasks}
                for future in as_completed(futures):
                    done_name = future.result()
                    logger.info("Completed test condition: %s", done_name)

    with test_info_path.open("w", encoding="utf-8") as f:
        json.dump(test_params, f, indent=4)


def run_prepare(
    config: dict,
    sources: Optional[List[str]] = None,
    split_mode: Optional[str] = None,
    stages: Tuple[str, ...] = STAGES,
    regen_test: bool = False,
    workers: Optional[int] = None,
) -> None:
    """Build the offline arrays.

    stages: "trainval" -> data/processed/<source>/<split_mode>/ ; "test" -> data/processed/<source>/ ;
            "valnoise" -> noisy validation sets in data/processed/<source>/<split_mode>/ (needed by evaluate.py);
            "trainnoise" -> AWGN copies of the train set (training.augmentation.signal_awgn, needed by train.py).
    Each finished stage gets a marker (see data_ready.py) that lets train/evaluate reuse it."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    project_root = Path(__file__).resolve().parents[1]
    data_config = config["data"]
    labels_config = config["labels"]
    split_cfg = config["split"]
    split_mode = split_mode or split_cfg.get("mode", "file_level")
    if split_mode not in VALID_SPLIT_MODES:
        raise ValueError(f"Invalid split.mode '{split_mode}'. Must be one of {VALID_SPLIT_MODES}")
    for stage in stages:
        if stage not in ALL_STAGES:
            raise ValueError(f"Invalid stage '{stage}'. Must be one of {ALL_STAGES}")

    eval_config = config.get("evaluation", {})
    raw_path = project_root / data_config["raw_path"]
    test_path = project_root / data_config["test_path"]
    processed_path = project_root / data_config["processed_path"]
    normal_subdir = data_config["normal_subdir"]
    fault_subdirs = data_config["fault_subdirs"]
    active_sources = list(sources) if sources else data_config["active_sources"]
    window_size = int(data_config["window_size"])
    overlap = int(data_config["overlap"])
    image_size = int(data_config["image_size"])
    gaf_batch_size = max(int(data_config.get("gaf_batch_size", 1024)), 512)
    seed = prep_seed(config)
    cwt_cfg = data_config.get("cwt", {})
    cwt_variants = resolve_cwt_variants(cwt_cfg)
    selected_cwt_wavelet = cwt_cfg["wavelet"]
    snr_db_list = eval_config.get("snr_db_list", [0, -2, -4, -6, -8, -10, -12])
    nonstat_cfg = eval_config.get("nonstationary", {"enabled": True, "snr_base_db": -8, "delta_db": 5})

    n_workers = workers or min(6, max(1, (os.cpu_count() or 4) - 1))
    logger.info(
        "Initializing Data Preparation Pipeline (device=%s, test_workers=%d, batch_size=%d, stages=%s)...",
        device,
        n_workers,
        gaf_batch_size,
        list(stages),
    )
    logger.info(
        "Split mode: %s | Active Sources: %s | Window Size: %d | Overlap: %d | Image Size: %d | CWT variants: %s | Selected: %s | Split seed: %d",
        split_mode,
        active_sources,
        window_size,
        overlap,
        image_size,
        list(cwt_variants),
        selected_cwt_wavelet,
        seed,
    )

    for source in active_sources:
        logger.info("\n" + "=" * 60)
        logger.info("Processing source: %s", source)
        logger.info("=" * 60)
        raw_normal_dir = raw_path / normal_subdir
        test_normal_dir = test_path / normal_subdir
        raw_fault_dir = raw_path / fault_subdirs[source]
        test_fault_dir = test_path / fault_subdirs[source]
        for folder in (raw_normal_dir, test_normal_dir, raw_fault_dir, test_fault_dir):
            if not folder.is_dir():
                raise FileNotFoundError(f"Directory not found: {folder}")
        train_val_df = build_metadata(raw_normal_dir, raw_fault_dir, labels_config)
        test_df = build_metadata(test_normal_dir, test_fault_dir, labels_config)
        validate_train_val_vs_test(train_val_df, test_df)

        source_output = processed_path / source
        mode_output = source_output / split_mode

        if "trainval" in stages:
            clear_ready(config, project_root, source, "trainval", split_mode)
            _prepare_trainval(
                source, split_mode, split_cfg, train_val_df, test_df, mode_output, window_size, overlap,
                image_size, gaf_batch_size, seed, snr_db_list, nonstat_cfg, cwt_cfg, cwt_variants, device,
            )
            stamp_ready(config, project_root, source, "trainval", split_mode)

        if "valnoise" in stages:
            clear_ready(config, project_root, source, "valnoise", split_mode)
            _prepare_valnoise(
                source, split_mode, split_cfg, train_val_df, mode_output, window_size, overlap, image_size,
                gaf_batch_size, seed, config, cwt_variants, device,
            )
            stamp_ready(config, project_root, source, "valnoise", split_mode)

        if "trainnoise" in stages:
            clear_ready(config, project_root, source, "trainnoise", split_mode)
            _prepare_trainnoise(
                source, split_mode, split_cfg, train_val_df, mode_output, window_size, overlap, image_size,
                gaf_batch_size, seed, config, cwt_variants, device,
            )
            stamp_ready(config, project_root, source, "trainnoise", split_mode)

        if "test" in stages:
            clear_ready(config, project_root, source, "test")
            _prepare_test(
                source, test_df, source_output, window_size, overlap, image_size, gaf_batch_size, seed,
                snr_db_list, nonstat_cfg, cwt_cfg, cwt_variants, regen_test, n_workers,
            )
            stamp_ready(config, project_root, source, "test")
        logger.info("Successfully finished data preparation for source: %s", source)

    logger.info("\nData preparation pipeline completed successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare CWRU data (train/val per split.mode + shared noisy test sets)."
    )
    parser.add_argument("--regen-test", action="store_true", help="Rebuild test sets even if they already exist.")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel CPU processes for test sets.")
    parser.add_argument(
        "--val-noise",
        action="store_true",
        help="Also build the noisy VALIDATION sets (normally built automatically by src/evaluate.py).",
    )
    parser.add_argument(
        "--train-noise",
        action="store_true",
        help="Also build the AWGN train copies (needs training.augmentation.signal_awgn.enabled; normally automatic).",
    )
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=VALID_SPLIT_MODES,
        default=None,
        help="Split mode(s) to prepare (default: split.mode from the config). Example: --mode file_level window_level",
    )
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    config = load_config(project_root / "configs" / "config.yaml")
    for mode in args.mode or [None]:
        run_prepare(
            config,
            split_mode=mode,
            stages=STAGES + (("valnoise",) if args.val_noise else ()) + (("trainnoise",) if args.train_noise else ()),
            regen_test=args.regen_test,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()

