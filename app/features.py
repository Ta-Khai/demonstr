from __future__ import annotations
import numpy as np
import pywt
import torch
import torch.nn.functional as F
from .config import validate_feature

PREVIEW_CHANNELS = ("gasf", "gadf", "cwt")


def model_input(preview, config, raw=None):
    """Select declared model channels from the same window's three-image preview."""
    validate_feature(config)
    if config["channel_order"] == ["raw1d"]:
        if raw is None or len(raw) != config["window"]:
            raise ValueError("Raw1D requires the same complete signal window")
        return np.ascontiguousarray(normalize(raw)[None])
    if preview.shape != (3, config["image_size"], config["image_size"]) or not np.isfinite(preview).all():
        raise ValueError("Invalid preview feature tensor")
    return np.ascontiguousarray(preview[[PREVIEW_CHANNELS.index(c) for c in config["channel_order"]]], dtype=np.float32)


def normalize(x):
    x = np.asarray(x, np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Window contains NaN or Inf")
    lo, hi = x.min(), x.max()
    return (2*(x-lo)/(hi-lo)-1).astype(np.float32) if hi > lo else np.zeros_like(x)


class Features:
    def __init__(self, config):
        self.c = validate_feature(config)
        n, size = config["window"], config["image_size"]
        b = np.linspace(0, n, size+1).astype(np.int64)
        m = np.zeros((n, size), np.float32)
        for j in range(size):
            m[b[j]:b[j+1], j] = 1/(b[j+1]-b[j])
        self.m = torch.from_numpy(m)
        c = config["cwt"]
        self.scales = (np.geomspace if c["scale_spacing"] == "geometric" else np.linspace)(c["min_scale"], c["max_scale"], c["scales"]).astype(np.float32)

    @torch.inference_mode()
    def __call__(self, raw):
        if len(raw) != self.c["window"]:
            raise ValueError("Unexpected window length")
        x = normalize(raw)
        cos = (torch.from_numpy(x)[None] @ self.m).clamp(-1, 1)[0]
        sin = (1-cos*cos).clamp_min(0).sqrt()
        gasf = cos[:, None]*cos[None, :] - sin[:, None]*sin[None, :]
        gadf = sin[:, None]*cos[None, :] - cos[:, None]*sin[None, :]
        c = self.c["cwt"]
        coeff, _ = pywt.cwt(x, self.scales, c["wavelet"], sampling_period=1/self.c["training_fs_hz"], method=c["method"])
        mag = torch.from_numpy(np.abs(coeff).astype(np.float32))[None, None]
        mag = F.interpolate(mag, (self.c["image_size"],)*2, mode="bilinear", align_corners=False)[0, 0]
        lo, hi = mag.min(), mag.max()
        if hi > lo:
            cwt = 2*(mag-lo)/(hi-lo).clamp_min(1e-8)-1 if c["normalization"] == "minmax" else 2*mag/hi.clamp_min(1e-8)-1
        else:
            cwt = torch.zeros_like(mag)
        tensor = torch.stack([gasf, gadf, cwt]).numpy()
        if not np.isfinite(tensor).all():
            raise ValueError("Non-finite feature tensor")
        return tensor
