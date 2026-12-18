"""
In-memory data for input_type == "raw1d": nothing is written to data/processed.

The .mat files are read, split (split.mode), windowed and normalised straight into RAM every
time training / evaluation starts (a few seconds for CWRU). It uses exactly the same functions
and seeds as prepare_data.py, so the train/val/test windows are identical to what the offline
pipeline would produce:
  * file split / window split   : prepare_data.build_train_val_windows (seed = split.seed)
  * per-window normalisation    : prepare_data.normalize_per_window     ([-1, 1])
  * test noise per condition    : prepare_data.add_awgn / add_nonstationary_noise,
                                  rng = default_rng([split.seed, condition index])
Noisy test windows are generated lazily, only for the conditions that are requested.
Noisy VALIDATION windows (model selection) are generated the same way with a different noise seed
(see src/val_noise.py): noise is added to the raw validation windows before normalisation.
"""

import json
import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from data_ready import prep_seed

logger = logging.getLogger(__name__)

_CACHE = {}  # bundle per (source, split config, windowing, raw/test folders) -> reused inside one process


class ArrayDataset1D(Dataset):
    """Normalised windows [N, window] held in RAM -> (tensor [1, window], label)."""

    def __init__(self, windows: np.ndarray, labels: np.ndarray):
        if windows.ndim != 2 or len(windows) != len(labels):
            raise ValueError(f"Invalid raw 1D arrays: windows {windows.shape}, labels {np.shape(labels)}")
        self.data = np.ascontiguousarray(windows, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.data[idx].copy()).unsqueeze(0), torch.tensor(int(self.labels[idx]), dtype=torch.long)


def _test_conditions(config: dict):
    """Same list and order as prepare_data (the index seeds the noise)."""
    ev = config.get("evaluation", {})
    snr_db_list = ev.get("snr_db_list", [0, -2, -4, -6, -8, -10, -12])
    nonstat_cfg = ev.get("nonstationary", {"enabled": True, "snr_base_db": -8, "delta_db": 5})
    conditions = [("clean", None, None)]
    conditions += [(f"snr_{snr_db}", "awgn", float(snr_db)) for snr_db in snr_db_list]
    if nonstat_cfg.get("enabled", True):
        base_snr = float(nonstat_cfg.get("snr_base_db", -8))
        int_base = int(base_snr) if base_snr.is_integer() else base_snr
        conditions.append((f"nonstat_{int_base}", "nonstat", base_snr))
    return conditions, float(nonstat_cfg.get("delta_db", 5))


def _condition_name(condition: str) -> str:
    if condition in ("clean", "test"):
        return "clean"
    return condition[len("test_"):] if condition.startswith("test_") else condition


def _get_bundle(config: dict, source: str) -> dict:
    d, split_cfg = config["data"], config["split"]
    mode = split_cfg.get("mode", "file_level")
    window_size, overlap = int(d["window_size"]), int(d["overlap"])
    seed = prep_seed(config)
    key = json.dumps(
        {
            "source": source,
            "mode": mode,
            "window": [window_size, overlap],
            "seed": seed,
            "split": split_cfg.get("file_level", {}).get(source) if mode == "file_level" else split_cfg.get("window_level"),
            "raw": [d["raw_path"], d["test_path"], d["normal_subdir"], d["fault_subdirs"][source]],
            "labels": config["labels"],
        },
        sort_keys=True,
        default=str,
    )
    if key in _CACHE:
        return _CACHE[key]

    from prepare_data import (  # lazy: prepare_data pulls in torch / pywt
        build_metadata,
        build_train_val_windows,
        extract_all_raw_windows,
        normalize_per_window,
        validate_splits,
        validate_train_val_vs_test,
    )

    root = Path(__file__).resolve().parents[1]
    raw, test = root / d["raw_path"], root / d["test_path"]
    folders = [raw / d["normal_subdir"], test / d["normal_subdir"], raw / d["fault_subdirs"][source], test / d["fault_subdirs"][source]]
    for folder in folders:
        if not folder.is_dir():
            raise FileNotFoundError(f"Directory not found: {folder}")

    logger.info("raw1d: building windows in memory (source=%s, split=%s, split seed=%d)...", source, mode, seed)
    train_val_df = build_metadata(folders[0], folders[2], config["labels"])
    test_df = build_metadata(folders[1], folders[3], config["labels"])
    validate_train_val_vs_test(train_val_df, test_df)
    tr_w, tr_l, va_w, va_l, _, frames = build_train_val_windows(
        train_val_df, source, mode, split_cfg, window_size, overlap, seed
    )
    if mode == "file_level":
        validate_splits(frames["train_files"], frames["val_files"], test_df)
    raw_test, test_labels = extract_all_raw_windows(test_df, source, window_size, overlap)
    logger.info(
        "raw1d windows -> Train: %d | Val: %d | Test: %d | class counts train: %s | val: %s",
        len(tr_l), len(va_l), len(test_labels),
        {int(k): int(v) for k, v in zip(*np.unique(tr_l, return_counts=True))},
        {int(k): int(v) for k, v in zip(*np.unique(va_l, return_counts=True))},
    )
    bundle = {
        "train": (normalize_per_window(tr_w), tr_l),
        "val": (normalize_per_window(va_w), va_l),
        "raw_val": va_w,
        "val_cache": {},
        "raw_test": raw_test,
        "test_labels": test_labels,
        "seed": seed,
        "test_cache": {},
    }
    _CACHE.clear()  # keep a single bundle in RAM
    _CACHE[key] = bundle
    return bundle


def _test_dataset(config: dict, bundle: dict, condition: str) -> ArrayDataset1D:
    name = _condition_name(condition)
    cache = bundle["test_cache"]
    if name not in cache:
        from prepare_data import add_awgn, add_nonstationary_noise, normalize_per_window

        conditions, delta = _test_conditions(config)
        for idx, (cond_name, kind, value) in enumerate(conditions):
            if cond_name == name:
                break
        else:
            raise ValueError(f"Unknown test condition '{condition}'. Available: {[c[0] for c in conditions]}")
        rng = np.random.default_rng([bundle["seed"], idx])
        raw = bundle["raw_test"]
        if kind == "awgn":
            windows = add_awgn(raw, snr_db=value, rng=rng)
        elif kind == "nonstat":
            windows = add_nonstationary_noise(raw, snr_base_db=value, rng=rng, delta_db=delta)
        else:
            windows = raw
        cache[name] = normalize_per_window(windows)
    return ArrayDataset1D(cache[name], bundle["test_labels"])


def _val_dataset(config: dict, bundle: dict, condition: str) -> ArrayDataset1D:
    """Validation windows of one condition ('clean' or e.g. 'snr_-4'), noise added before normalisation."""
    from val_noise import condition_name, make_noisy_val_windows

    name = condition_name(condition)
    if name == "clean":
        return ArrayDataset1D(*bundle["val"])
    cache = bundle["val_cache"]
    if name not in cache:
        from prepare_data import normalize_per_window

        cache[name] = normalize_per_window(make_noisy_val_windows(bundle["raw_val"], config, name))
    return ArrayDataset1D(cache[name], bundle["val"][1])


def make_raw1d_datasets(config: dict, source: str, test_condition: str = "clean"):
    """(train, val, test) datasets built in memory."""
    bundle = _get_bundle(config, source)
    return (
        ArrayDataset1D(*bundle["train"]),
        ArrayDataset1D(*bundle["val"]),
        _test_dataset(config, bundle, test_condition),
    )


def make_raw1d_test_dataset(config: dict, condition: str = "clean", source: Optional[str] = None) -> ArrayDataset1D:
    source = source or config["data"]["active_sources"][0]
    return _test_dataset(config, _get_bundle(config, source), condition)



def make_raw1d_val_dataset(config: dict, condition: str = "clean", source: Optional[str] = None) -> ArrayDataset1D:
    source = source or config["data"]["active_sources"][0]
    return _val_dataset(config, _get_bundle(config, source), condition)
