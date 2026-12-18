"""
Feature Representation Visualizer: 1D Signal vs GAF (GASF/GADF) vs CWT (cmor100-1)
Generates side-by-side comparison plots of vibration features.

The sample window is taken from the first fault file under data.raw_path (signals are no longer
saved as .npy by prepare_data.py); a synthetic bearing-fault signal is used if no raw data is found.

Reference for CWT cmor100-1:
Yang et al., "EffiMultiOrthoBearNet: An Efficient Lightweight Architecture
for Bearing Fault Diagnosis", MDPI Electronics 2024, 13(15), 3081.
"""

from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

src_dir = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(src_dir))
from prepare_data import (  # noqa: E402
    build_cwt_scales,
    build_metadata,
    compute_cwt_scalogram,
    load_config,
    load_signal,
    normalize_per_window,
    sliding_window,
)
from pyts.image import GramianAngularField  # noqa: E402


def generate_comparison_plot(
    window: np.ndarray,
    output_path: Path,
    image_size: int = 224,
    wavelet: str = "cmor100-1",
    scales: np.ndarray = None,
    sampling_rate: int = 12000,
    method: str = "conv",
    normalization: str = "minmax",
    title_suffix: str = "Bearing Vibration Sample",
) -> None:
    """
    Generate and save a 2x2 comparison plot:
    - Top-Left: Normalized 1D Signal
    - Top-Right: CWT Scalogram (cmor100-1)
    - Bottom-Left: GASF (Gramian Angular Summation Field)
    - Bottom-Right: GADF (Gramian Angular Difference Field)
    """
    norm_w = normalize_per_window(window).reshape(-1)
    gasf_trans = GramianAngularField(method="summation", image_size=image_size, sample_range=None)
    gadf_trans = GramianAngularField(method="difference", image_size=image_size, sample_range=None)
    gasf = gasf_trans.transform(norm_w.reshape(1, -1))[0]
    gadf = gadf_trans.transform(norm_w.reshape(1, -1))[0]
    scales = np.asarray(scales if scales is not None else np.arange(1, 129), dtype=np.float32)
    cwt_img = compute_cwt_scalogram(
        norm_w,
        wavelet=wavelet,
        scales=scales,
        sampling_rate=sampling_rate,
        image_size=image_size,
        method=method,
        normalization=normalization,
    )[0]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f"Feature Representations Comparison — {title_suffix}", fontsize=14, fontweight="bold")
    axes[0, 0].plot(norm_w, color="#1f77b4", linewidth=1.0)
    axes[0, 0].set_title(f"Normalized 1D Signal (L={len(norm_w)})")
    axes[0, 0].set_xlabel("Time (samples)")
    axes[0, 0].set_ylabel("Amplitude [-1, 1]")
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)
    im_cwt = axes[0, 1].imshow(
        cwt_img,
        cmap="viridis",
        origin="lower",
        extent=[0, len(norm_w), float(scales.min()), float(scales.max())],
        aspect="auto",
    )
    axes[0, 1].set_title(f"CWT Scalogram ({wavelet}, {image_size}x{image_size})")
    axes[0, 1].set_xlabel("Time (samples)")
    axes[0, 1].set_ylabel("Scales")
    fig.colorbar(im_cwt, ax=axes[0, 1], fraction=0.046, pad=0.04)
    im_gasf = axes[1, 0].imshow(gasf, cmap="rainbow", origin="lower", vmin=-1.0, vmax=1.0)
    axes[1, 0].set_title(f"GASF (Summation Field, {image_size}x{image_size})")
    axes[1, 0].set_xlabel("Time Step i")
    axes[1, 0].set_ylabel("Time Step j")
    fig.colorbar(im_gasf, ax=axes[1, 0], fraction=0.046, pad=0.04)
    im_gadf = axes[1, 1].imshow(gadf, cmap="rainbow", origin="lower", vmin=-1.0, vmax=1.0)
    axes[1, 1].set_title(f"GADF (Difference Field, {image_size}x{image_size})")
    axes[1, 1].set_xlabel("Time Step i")
    axes[1, 1].set_ylabel("Time Step j")
    fig.colorbar(im_gadf, ax=axes[1, 1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Comparison plot successfully saved to: {output_path}")


def load_sample_window(project_root: Path, config: dict, window_size: int, overlap: int):
    """First window of the first fault file in data.raw_path, or None if raw data is unavailable."""
    data_cfg = config["data"]
    source = data_cfg["active_sources"][0]
    normal_dir = project_root / data_cfg["raw_path"] / data_cfg["normal_subdir"]
    fault_dir = project_root / data_cfg["raw_path"] / data_cfg["fault_subdirs"][source]
    try:
        meta = build_metadata(normal_dir, fault_dir, config["labels"])
        row = meta[meta["fault_type"] != "Normal"].iloc[0]
        windows = sliding_window(load_signal(Path(row["source_path"]), source), window_size, overlap)
        return windows[0], f"Raw {source} file {row['sample_id']} ({row['fault_type']})"
    except Exception as exc:
        print(f"Raw data not usable ({exc}); falling back to a synthetic signal.")
        return None


def main():
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "configs" / "config.yaml"
    config = load_config(config_path)
    data_cfg = config["data"]
    cwt_cfg = data_cfg.get("cwt", {})
    image_size = int(data_cfg.get("image_size", 224))
    window_size = int(data_cfg.get("window_size", 1024))
    overlap = int(data_cfg.get("overlap", 512))
    wavelet = cwt_cfg.get("wavelet", "cmor100-1")
    variants = cwt_cfg.get("variants", {})
    if wavelet not in variants:
        raise ValueError(f"Selected CWT wavelet '{wavelet}' is missing from data.cwt.variants")
    variant = variants[wavelet]
    scales = build_cwt_scales(variant)
    method = variant.get("method", "conv")
    normalization = variant.get("normalization", "minmax")
    sampling_rate = int(cwt_cfg.get("sampling_rate", 12000))
    loaded = load_sample_window(project_root, config, window_size, overlap)
    if loaded is not None:
        sample_window, desc = loaded
    else:
        t = np.linspace(0, window_size / sampling_rate, window_size, endpoint=False)
        f_fault = 120.0
        carrier = np.sin(2 * np.pi * 3000 * t)
        impacts = np.zeros_like(t)
        period = int(sampling_rate / f_fault)
        for idx in range(0, window_size, period):
            decay_len = min(60, window_size - idx)
            impacts[idx : idx + decay_len] += np.exp(-np.linspace(0, 5, decay_len))
        sample_window = carrier * impacts + 0.1 * np.random.randn(window_size)
        desc = "Synthetic Bearing Fault Signal"
    out_file = project_root / "results" / "comparison_gaf_vs_cwt.png"
    generate_comparison_plot(
        window=sample_window,
        output_path=out_file,
        image_size=image_size,
        wavelet=wavelet,
        scales=scales,
        sampling_rate=sampling_rate,
        method=method,
        normalization=normalization,
        title_suffix=desc,
    )


if __name__ == "__main__":
    main()
