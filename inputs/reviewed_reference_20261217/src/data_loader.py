"""
Data Loader Module for CWRU Bearing Fault Diagnosis (ResNet18 feature benchmark)

Supported input types (data.input_type):
  'gasf'             : GASF only                          -> [B, 1, H, W]
  'gadf'             : GADF only                          -> [B, 1, H, W]
  'gasf_gadf_stack'  : GASF + GADF (Channel Stacking)     -> [B, 2, H, W]
  'gasf_gadf_wsum'   : GASF + GADF (Weighted Sum)         -> [B, 2, H, W]  (fused inside the model)
  'gasf_gadf_dual'   : GASF + GADF (Dual-Branch Fusion)   -> [B, 2, H, W]  (split inside the model)
  'cwt'              : selected offline CWT variant       -> [B, 1, H, W]
  'raw1d'            : normalized raw windows              -> [B, 1, window]
                       (built IN MEMORY by src/raw1d_memory.py; nothing is read from data/processed)

Composite types (GAF computed from <split>_win.npy; CWT loaded from the selected offline variant):
  tokens gasf|gadf|fusion|cwt joined by '_', e.g. 'gasf_gadf', 'gasf_gadf_cwt',
  'gasf_gadf_fusion_cwt'  -> [B, n_tokens, H, W]
  (GAF is computed per batch; CWT uses the selected data.cwt variant)

Directory layout produced by src/prepare_data.py:
  data/processed/<source>/<split.mode>/{train,val}_gaf.npy
  data/processed/<source>/<split.mode>/{train,val}_cwt_<wavelet>.npy (all variants)
  data/processed/<source>/test_<condition>_cwt_<wavelet>.npy
  data/processed/<source>/<split.mode>/val_<condition>_{gaf,win,labels}.npy, val_<condition>_cwt_<wavelet>.npy
      (noisy validation sets, built by the "valnoise" stage; see src/val_noise.py)
  data/processed/<source>/<split.mode>/train_awgn<k>_{win,labels}.npy, train_awgn<k>_cwt_<wavelet>.npy
      (AWGN copies of the train set, built by the "trainnoise" stage when
       training.augmentation.signal_awgn.enabled; used by NoisyTrainDataset, TRAIN only)
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data_ready import train_noise_cfg, train_noise_prefix
from imbalance import make_weighted_sampler
from features import FeatureCollate  # composite types: features built per batch (src/features.py)

# ---------------------------------------------------------------------------
# Composite (Kaggle-compatible) input types: tokens gasf|gadf|fusion|cwt joined by '_'
# e.g. 'gasf_gadf', 'gasf_gadf_cwt'  -> one channel per token, in the given order.
# ---------------------------------------------------------------------------
COMPOSITE_TOKENS = ("gasf", "gadf", "fusion", "cwt")
_LEGACY_INPUT_TYPES = {"gasf", "gadf", "cwt", "gasf_gadf_stack", "gasf_gadf_wsum", "gasf_gadf_dual"}


def _composite_tokens(input_type):
    if not isinstance(input_type, str) or input_type in _LEGACY_INPUT_TYPES:
        return None
    tokens = input_type.split("_")
    if len(tokens) < 2 or len(set(tokens)) != len(tokens) or any(t not in COMPOSITE_TOKENS for t in tokens):
        return None
    return tokens


def is_composite_input_type(input_type) -> bool:
    return _composite_tokens(input_type) is not None


def composite_channels(input_type: str) -> int:
    tokens = _composite_tokens(input_type)
    if tokens is None:
        raise ValueError(f"'{input_type}' is not a composite input_type")
    return len(tokens)


def composite_label(input_type: str) -> str:
    tokens = _composite_tokens(input_type)
    if tokens is None:
        raise ValueError(f"'{input_type}' is not a composite input_type")
    return " + ".join(t.upper() for t in tokens)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature registry. The three GASF + GADF fusion strategies compared in this project:
#   GASF + GADF (Channel Stacking)
#   GASF + GADF (Weighted Sum)
#   GASF + GADF (Dual-Branch Fusion)
# ---------------------------------------------------------------------------
class _LabelDict(dict):
    """Legacy labels + on-the-fly label for composite types (so INPUT_TYPE_LABELS[kind] always works)."""

    def __missing__(self, key):
        if is_composite_input_type(key):
            return composite_label(key)
        raise KeyError(key)


INPUT_TYPE_LABELS = _LabelDict(
    {
        "gasf": "GASF",
        "gadf": "GADF",
        "gasf_gadf_stack": "GASF + GADF (Channel Stacking)",
        "gasf_gadf_wsum": "GASF + GADF (Weighted Sum)",
        "gasf_gadf_dual": "GASF + GADF (Dual-Branch Fusion)",
        "cwt": "CWT (selected wavelet)",
        "raw1d": "Raw 1D Signal",
    }
)
VALID_INPUT_TYPES = set(INPUT_TYPE_LABELS)
GAF_FUSION_INPUT_TYPES = {"gasf_gadf_stack", "gasf_gadf_wsum", "gasf_gadf_dual"}
VALID_SPLIT_MODES = {"file_level", "window_level"}


def get_file_suffix(input_type: str, config: Optional[dict] = None) -> str:
    """Resolve the processed array suffix; legacy CWT follows data.cwt.wavelet."""
    if is_composite_input_type(input_type) or input_type == "raw1d":
        return "win.npy"  # normalized windows; CWT channel is loaded from its selected offline file
    if input_type == "cwt":
        cwt_cfg = (config or {}).get("data", {}).get("cwt", {})
        wavelet = cwt_cfg.get("wavelet", "cmor100-1")
        return f"cwt_{wavelet}.npy"
    return "gaf.npy"


def get_cwt_filename(config: dict) -> str:
    """Filename for the selected offline CWT wavelet."""
    wavelet = config.get("data", {}).get("cwt", {}).get("wavelet", "cmor100-1")
    return f"cwt_{wavelet}.npy"


def get_split_mode(config: dict) -> str:
    mode = config.get("split", {}).get("mode", "file_level")
    if mode not in VALID_SPLIT_MODES:
        raise ValueError(f"Invalid split.mode: '{mode}'. Must be one of {VALID_SPLIT_MODES}")
    return mode


class CWRUDataset(Dataset):
    """
    Dataset over memory-mapped .npy files.
      - GAF files have shape [N, 2, H, W]  (channel 0 = GASF, channel 1 = GADF)
      - CWT files have shape [N, 1, H, W]
    """

    def __init__(
        self,
        data_path: Union[str, Path],
        labels_path: Union[str, Path],
        input_type: str = "gasf_gadf_stack",
        cwt_path: Optional[Union[str, Path]] = None,
    ):
        self.data_path = Path(data_path)
        self.labels_path = Path(labels_path)
        self.input_type = input_type
        self.composite = is_composite_input_type(self.input_type)
        self.cwt_path = Path(cwt_path) if cwt_path is not None else None
        self.cwt_data = None
        if self.input_type not in VALID_INPUT_TYPES and not self.composite:
            raise ValueError(
                f"Invalid input_type: '{self.input_type}'. Must be one of {sorted(VALID_INPUT_TYPES)} "
                f"or tokens of gasf|gadf|fusion|cwt joined by '_'"
            )
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
        if not self.labels_path.exists():
            raise FileNotFoundError(f"Labels file not found: {self.labels_path}")
        self.data = np.load(self.data_path, mmap_mode="r")
        self.labels = np.load(self.labels_path, mmap_mode="r")
        if len(self.data) != len(self.labels):
            raise ValueError(
                f"Sample count mismatch: {len(self.data)} data samples vs {len(self.labels)} labels. "
                f"Files: {self.data_path.name}, {self.labels_path.name}"
            )
        if self.input_type == "raw1d":
            if self.data.ndim != 2:
                raise ValueError(
                    f"Unexpected raw 1D array shape {self.data.shape}; expected [N, window] in {self.data_path.name}."
                )
            logger.debug("Initialized raw 1D dataset | path=%s | shape=%s", self.data_path.name, self.data.shape)
            return
        if self.composite:
            if self.data.ndim != 2:
                raise ValueError(
                    f"Unexpected shape {self.data.shape} in {self.data_path.name} for composite input_type "
                    f"'{self.input_type}' (expected [N, window]). Re-run 'python src/prepare_data.py' "
                    f"to generate *_win.npy."
                )
            if "cwt" in _composite_tokens(self.input_type):
                if self.cwt_path is None or not self.cwt_path.exists():
                    raise FileNotFoundError(
                        f"Precomputed CWT file is required for '{self.input_type}': {self.cwt_path}"
                    )
                self.cwt_data = np.load(self.cwt_path, mmap_mode="r")
                if self.cwt_data.ndim != 4 or self.cwt_data.shape[1] != 1 or len(self.cwt_data) != len(self.data):
                    raise ValueError(
                        f"Invalid precomputed CWT array {self.cwt_path}: shape={self.cwt_data.shape}; expected [N, 1, H, W]"
                    )
            logger.debug(
                "Initialized CWRUDataset (windows) | path=%s | shape=%s | cwt_path=%s | input_type=%s",
                self.data_path.name,
                self.data.shape,
                self.cwt_path,
                self.input_type,
            )
            return
        expected_channels = 1 if self.input_type == "cwt" else 2
        if self.data.ndim != 4 or self.data.shape[1] != expected_channels:
            raise ValueError(
                f"Unexpected shape {self.data.shape} in {self.data_path.name} for input_type "
                f"'{self.input_type}' (expected [N, {expected_channels}, H, W])."
            )
        logger.debug(
            "Initialized CWRUDataset | path=%s | shape=%s | input_type=%s",
            self.data_path.name,
            self.data.shape,
            self.input_type,
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        item = np.asarray(self.data[idx], dtype=np.float32)
        if self.input_type == "raw1d":
            tensor_data = torch.from_numpy(item.copy()).unsqueeze(0)
            label = torch.tensor(int(self.labels[idx]), dtype=torch.long)
            return (tensor_data, label)
        if self.composite:
            label = torch.tensor(int(self.labels[idx]), dtype=torch.long)
            window_tensor = torch.from_numpy(item.copy())
            if self.cwt_data is not None:
                cwt_tensor = torch.from_numpy(np.asarray(self.cwt_data[idx], dtype=np.float32).copy())
                return (window_tensor, cwt_tensor, label)
            return (window_tensor, label)
        if self.input_type == "gasf":
            tensor_data = torch.from_numpy(item[0:1].copy())
        elif self.input_type == "gadf":
            tensor_data = torch.from_numpy(item[1:2].copy())
        else:
            # gasf_gadf_stack / gasf_gadf_wsum / gasf_gadf_dual keep both channels
            # (the model decides how to fuse them); cwt keeps its single channel.
            tensor_data = torch.from_numpy(item.copy())
        label = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return (tensor_data, label)


class NoisyTrainDataset(Dataset):
    """TRAIN-only signal-level AWGN augmentation from precomputed copies (training.augmentation.signal_awgn).

    Item i is taken from a random noisy copy with probability p (decided per sample, per epoch), otherwise from the
    clean set. All copies hold the same windows in the same order, so the label never changes."""

    def __init__(self, clean: Dataset, noisy: list, probability: float):
        if not noisy:
            raise ValueError("NoisyTrainDataset needs at least one noisy copy.")
        for ds in noisy:
            if len(ds) != len(clean) or not np.array_equal(np.asarray(ds.labels), np.asarray(clean.labels)):
                raise ValueError("Noisy train copies do not match the clean train set (rebuild the trainnoise stage).")
        self.clean, self.noisy, self.p = clean, list(noisy), float(probability)
        self.labels = clean.labels  # used by the weighted sampler / class weights

    def __len__(self) -> int:
        return len(self.clean)

    def __getitem__(self, idx: int):
        if self.p > 0 and torch.rand(()).item() < self.p:
            return self.noisy[int(torch.randint(len(self.noisy), ()).item())][idx]
        return self.clean[idx]


def _make_collate(config: dict, input_type: str):
    """collate_fn that builds composite features per batch; None for legacy input types."""
    if not is_composite_input_type(input_type):
        return None
    data_cfg = config["data"]
    # CWT is loaded from the selected offline variant; GAF/fusion remain in collate.
    feature_cfg = dict(data_cfg.get("features", {}))
    return FeatureCollate(
        input_type,
        window=int(data_cfg.get("window_size", 1024)),
        image_size=int(data_cfg.get("image_size", 224)),
        feature_cfg=feature_cfg,
    )


def _resolve_source(config: dict, source: Optional[str]) -> str:
    active_sources = config["data"]["active_sources"]
    if source is None:
        if len(active_sources) != 1:
            raise ValueError(
                f"Multiple active sources configured: {active_sources}. Specify source explicitly ('DE' or 'FE')."
            )
        source = active_sources[0]
    if source not in active_sources:
        raise ValueError(f"Source '{source}' not in configured active_sources: {active_sources}")
    return source


def _resolve_dirs(config: dict, source: Optional[str]) -> Tuple[Path, Path, str]:
    """Return (train_val_dir, test_dir, source)."""
    project_root = Path(__file__).resolve().parents[1]
    processed_root = project_root / config["data"]["processed_path"]
    source = _resolve_source(config, source)
    test_dir = processed_root / source
    if not test_dir.is_dir():
        raise FileNotFoundError(
            f"Processed directory not found: {test_dir}. Please run 'python src/prepare_data.py' first."
        )
    train_val_dir = test_dir / get_split_mode(config)
    if not train_val_dir.is_dir():
        raise FileNotFoundError(
            f"Train/val directory not found: {train_val_dir}. "
            f"Run 'python src/prepare_data.py' with split.mode='{get_split_mode(config)}' first."
        )
    return train_val_dir, test_dir, source


def _find_test_files(test_dir: Path, condition: str, suffix: str) -> Tuple[Path, Path]:
    name = (
        "clean"
        if condition in ("clean", "test")
        else (condition[len("test_") :] if condition.startswith("test_") else condition)
    )
    data_file = test_dir / f"test_{name}_{suffix}"
    label_file = test_dir / f"test_{name}_labels.npy"
    if not data_file.exists() or not label_file.exists():
        raise FileNotFoundError(
            f"Could not find test files for condition '{condition}': {data_file.name} / {label_file.name} under {test_dir}"
        )
    return data_file, label_file


def get_dataloaders(
    config: dict, source: Optional[str] = None, test_condition: str = "clean"
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build training, validation, and test DataLoaders.

    Train/val come from data/processed/<source>/<split.mode>/ ; test always comes from
    data/processed/<source>/ (separate test files, shared by both split modes).
    input_type='raw1d' skips data/processed entirely: its windows are built in memory.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    input_type = config["data"].get("input_type", "gasf_gadf_stack")
    if input_type == "raw1d":
        # 1D signal: windows are built in memory (no files in data/processed).
        from raw1d_memory import make_raw1d_datasets

        if train_noise_cfg(config) is not None:
            raise ValueError("training.augmentation.signal_awgn is not implemented for input_type='raw1d'.")
        source = _resolve_source(config, source)
        train_dataset, val_dataset, test_dataset = make_raw1d_datasets(config, source, test_condition)
    else:
        train_dataset, val_dataset, test_dataset, source = _load_offline_datasets(config, source, test_condition, input_type)

    batch_size = config["training"]["batch_size"]
    # In-memory 1D items are cheap: worker processes would only copy the arrays.
    num_workers = 0 if input_type == "raw1d" else config["training"].get("num_workers", 0)
    pin_memory = torch.cuda.is_available()
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }
    collate_fn = _make_collate(config, input_type)
    if collate_fn is not None:
        loader_kwargs["collate_fn"] = collate_fn

    # Class-imbalance handling is applied to TRAIN only.
    imbalance_cfg = config["training"].get("class_imbalance", {})
    method = imbalance_cfg.get(
        "method", "weighted_loss" if config["training"].get("use_class_weights", False) else "none"
    )
    sampler_cfg = imbalance_cfg.get("sampler", {})
    sampler = None

    if method in ("weighted_sampler", "combined"):
        sampler = make_weighted_sampler(
            train_dataset.labels,
            seed=config.get("seed", 42),
            power=sampler_cfg.get("power", 1.0),
            replacement=sampler_cfg.get("replacement", True),
            num_samples=sampler_cfg.get("num_samples"),
        )

    train_loader = DataLoader(train_dataset, sampler=sampler, shuffle=(sampler is None), **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    logger.info(
        "DataLoaders ready [%s | %s | split=%s] -> Train: %d, Val: %d, Test (%s): %d",
        source,
        INPUT_TYPE_LABELS[input_type],
        get_split_mode(config),
        len(train_dataset),
        len(val_dataset),
        test_condition,
        len(test_dataset),
    )
    return (train_loader, val_loader, test_loader)


def _load_offline_datasets(config: dict, source: Optional[str], test_condition: str, input_type: str):
    """Datasets backed by the offline arrays of src/prepare_data.py (every input_type except raw1d)."""
    train_val_dir, test_dir, source = _resolve_dirs(config, source)
    suffix = get_file_suffix(input_type, config)

    def make_dataset(directory: Path, prefix: str) -> CWRUDataset:
        cwt_path = (
            directory / f"{prefix}_{get_cwt_filename(config)}"
            if is_composite_input_type(input_type) and "cwt" in _composite_tokens(input_type)
            else None
        )
        return CWRUDataset(
            directory / f"{prefix}_{suffix}",
            directory / f"{prefix}_labels.npy",
            input_type=input_type,
            cwt_path=cwt_path,
        )

    train_dataset = make_dataset(train_val_dir, "train")
    noise_cfg = train_noise_cfg(config)
    if noise_cfg is not None:
        if not (is_composite_input_type(input_type) or input_type == "cwt"):
            raise ValueError(
                f"training.augmentation.signal_awgn supports composite input types (e.g. gasf_cwt) and 'cwt', "
                f"not '{input_type}'."
            )
        noisy = [make_dataset(train_val_dir, train_noise_prefix(k)) for k in range(noise_cfg["copies"])]
        train_dataset = NoisyTrainDataset(train_dataset, noisy, noise_cfg["probability"])
        logger.info(
            "Signal AWGN augmentation (TRAIN): %d precomputed copies, SNR ~ U%s dB, p=%.2f per sample",
            noise_cfg["copies"], noise_cfg["snr_db_range"], noise_cfg["probability"],
        )
    val_dataset = make_dataset(train_val_dir, "val")
    test_data_file, test_label_file = _find_test_files(test_dir, test_condition, suffix)
    test_cwt_path = (
        test_dir
        / f"test_{('clean' if test_condition in ('clean', 'test') else (test_condition[len('test_') :] if test_condition.startswith('test_') else test_condition))}_{get_cwt_filename(config)}"
        if is_composite_input_type(input_type) and "cwt" in _composite_tokens(input_type)
        else None
    )
    test_dataset = CWRUDataset(test_data_file, test_label_file, input_type=input_type, cwt_path=test_cwt_path)
    return train_dataset, val_dataset, test_dataset, source


def get_test_dataloader(config: dict, condition: str = "clean", source: Optional[str] = None) -> DataLoader:
    """
    Standalone test DataLoader for one evaluation condition.
    Condition examples: 'clean', 'snr_0', 'snr_-2', 'snr_-8', 'nonstat_-8'.
    """
    input_type = config["data"].get("input_type", "gasf_gadf_stack")
    if input_type == "raw1d":
        from raw1d_memory import make_raw1d_test_dataset

        return DataLoader(
            make_raw1d_test_dataset(config, condition, source),
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
    project_root = Path(__file__).resolve().parents[1]
    processed_root = project_root / config["data"]["processed_path"]
    active_sources = config["data"]["active_sources"]
    if source is None:
        source = active_sources[0]
    test_dir = processed_root / source
    data_file, label_file = _find_test_files(test_dir, condition, get_file_suffix(input_type, config))
    test_name = (
        "clean"
        if condition in ("clean", "test")
        else (condition[len("test_") :] if condition.startswith("test_") else condition)
    )
    cwt_path = (
        test_dir / f"test_{test_name}_{get_cwt_filename(config)}"
        if is_composite_input_type(input_type) and "cwt" in _composite_tokens(input_type)
        else None
    )
    dataset = CWRUDataset(data_file, label_file, input_type=input_type, cwt_path=cwt_path)
    batch_size = config["training"]["batch_size"]
    num_workers = config["training"].get("num_workers", 0)
    extra = {}
    collate_fn = _make_collate(config, input_type)
    if collate_fn is not None:
        extra["collate_fn"] = collate_fn
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        **extra,
    )


def get_val_dataloader(config: dict, condition: str = "clean", source: Optional[str] = None) -> DataLoader:
    """
    Standalone VALIDATION DataLoader for one condition (used for model selection by src/evaluate.py).
    Condition examples: 'clean', 'snr_0', 'snr_-4' (a 'val_' prefix is accepted).
    'clean' reads the validation arrays written by the trainval stage; noisy conditions read
    val_<condition>_* written by the valnoise stage (noise added to raw windows, seed != test seed).
    """
    from val_noise import condition_name, val_prefix

    input_type = config["data"].get("input_type", "gasf_gadf_stack")
    name = condition_name(condition)
    batch_size = config["training"]["batch_size"]
    if input_type == "raw1d":
        from raw1d_memory import make_raw1d_val_dataset

        return DataLoader(
            make_raw1d_val_dataset(config, name, source),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
    train_val_dir, _, source = _resolve_dirs(config, source)
    prefix = val_prefix(name)
    cwt_path = (
        train_val_dir / f"{prefix}_{get_cwt_filename(config)}"
        if is_composite_input_type(input_type) and "cwt" in _composite_tokens(input_type)
        else None
    )
    dataset = CWRUDataset(
        train_val_dir / f"{prefix}_{get_file_suffix(input_type, config)}",
        train_val_dir / f"{prefix}_labels.npy",
        input_type=input_type,
        cwt_path=cwt_path,
    )
    extra = {}
    collate_fn = _make_collate(config, input_type)
    if collate_fn is not None:
        extra["collate_fn"] = collate_fn
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config["training"].get("num_workers", 0),
        pin_memory=torch.cuda.is_available(),
        **extra,
    )


if __name__ == "__main__":
    from utils import setup_system

    config, device, root_dir = setup_system(module_name="data_loader_test", use_wandb=False)
    for in_type in ["gasf", "gasf_gadf_stack"]:
        test_cfg = dict(config)
        test_cfg["data"] = dict(config["data"])
        test_cfg["data"]["input_type"] = in_type
        try:
            tr, val, ts = get_dataloaders(test_cfg)
            x, y = next(iter(tr))
            logger.info("Sample batch [%s] -> x shape: %s | y shape: %s", in_type, list(x.shape), list(y.shape))
        except Exception as e:
            logger.warning("Test run with input_type=%s produced: %s", in_type, e)

