"""
Online feature extraction for the demo.

This is a line-by-line port of the `GAF` feature class from the Kaggle training notebook
(CWT_Moi.ipynb), so the demo feeds the network exactly the same images it was trained on.
Channels are stacked in the order written in input_type, e.g. gasf_gadf_cwt -> [GASF, GADF, CWT].
"""

import numpy as np
import torch
import torch.nn.functional as F

try:
    import pywt
except ImportError:  # CWT needs PyWavelets
    pywt = None

FEATURE_NAMES = ("gasf", "gadf", "fusion", "cwt")

SAMPLING_RATE = 12000
FUSION_W = 0.5



def parse_input_type(kind: str):
    tokens = kind.lower().split("_")
    if not tokens or any(t not in FEATURE_NAMES for t in tokens):
        raise ValueError(f"Invalid input_type: {kind}. Valid parts: {FEATURE_NAMES}")
    if len(tokens) != len(set(tokens)):
        raise ValueError(f"Repeated feature in input_type: {kind}")
    if "fusion" in tokens and not {"gasf", "gadf"}.issubset(tokens):
        raise ValueError("Feature 'fusion' needs both gasf and gadf.")
    return tokens


def paa_matrix(n: int, out: int) -> np.ndarray:
    b = np.linspace(0, n, out + 1).astype("int64")
    M = np.zeros((n, out), np.float64)
    for j in range(out):
        M[b[j] : b[j + 1], j] = 1.0 / (b[j + 1] - b[j])
    return M


class FeatureExtractor:
    def __init__(self, window_size, image_size, device, config=None):
        self.win, self.size, self.dev = int(window_size), int(image_size), device
        self.M = torch.from_numpy(paa_matrix(self.win, self.size)).float().to(device)
        cfg = dict(config or {})
        cwt_cfg = dict(cfg.get("cwt", {}))
        self.fusion_w = float(cfg.get("fusion_w", FUSION_W))
        self.fs = float(cfg.get("sampling_rate", SAMPLING_RATE))
        required_cwt_keys = ("wavelet", "scales", "min_scale", "max_scale", "scale_spacing", "method", "normalization")
        missing = [key for key in required_cwt_keys if key not in cwt_cfg]
        if missing:
            raise ValueError(f"Pass the selected data.cwt variant in the demo config; missing: {missing}")
        self.cwt_wavelet = cwt_cfg["wavelet"]
        self.cwt_method = cwt_cfg["method"]
        self.cwt_normalization = cwt_cfg["normalization"]
        n_scales = int(cwt_cfg["scales"])
        min_scale = float(cwt_cfg["min_scale"])
        max_scale = float(cwt_cfg["max_scale"])
        spacing = cwt_cfg["scale_spacing"]
        if spacing == "linear":
            self.cwt_scales = np.linspace(min_scale, max_scale, n_scales).astype(np.float32)
        elif spacing == "geometric":
            self.cwt_scales = np.geomspace(min_scale, max_scale, n_scales).astype(np.float32)
        else:
            raise ValueError("CWT scale_spacing must be 'linear' or 'geometric'")
    def _gaf(self, x, kind):
        c = (x.float() @ self.M).clamp_(-1.0, 1.0)
        s = (1.0 - c * c).clamp_min_(0.0).sqrt_()
        if kind == "gasf":
            img = c[:, :, None] * c[:, None, :] - s[:, :, None] * s[:, None, :]
        else:
            img = s[:, :, None] * c[:, None, :] - c[:, :, None] * s[:, None, :]
        return img.unsqueeze(1)

    def _cwt(self, x):
        if pywt is None:
            raise ImportError("CWT needs PyWavelets: pip install PyWavelets")
        coeff, _ = pywt.cwt(
            x.detach().float().cpu().numpy(),
            self.cwt_scales,
            self.cwt_wavelet,
            sampling_period=1.0 / self.fs,
            method=self.cwt_method,
            axis=-1,
        )  # [scales, B, win]
        mag = torch.from_numpy(np.abs(coeff).astype(np.float32)).to(x.device)
        mag = mag.permute(1, 0, 2).unsqueeze(1)
        mag = F.interpolate(mag, size=(self.size, self.size), mode="bilinear", align_corners=False)
        lo = mag.amin(dim=(2, 3), keepdim=True)
        hi = mag.amax(dim=(2, 3), keepdim=True)
        if self.cwt_normalization == "minmax":
            normalized = 2.0 * (mag - lo) / (hi - lo).clamp_min(1e-8) - 1.0
        elif self.cwt_normalization == "max":
            normalized = 2.0 * mag / hi.clamp_min(1e-8) - 1.0
        else:
            raise ValueError("CWT normalization must be 'minmax' or 'max'")
        return torch.where(hi > lo, normalized, torch.zeros_like(mag))

    @torch.no_grad()
    def __call__(self, normalized_windows, input_type):
        tokens = parse_input_type(input_type)
        x = torch.as_tensor(
            np.asarray(normalized_windows, dtype=np.float32)
            if not isinstance(normalized_windows, torch.Tensor)
            else normalized_windows
        ).float()
        if x.ndim != 2 or x.shape[1] != self.win:
            raise ValueError(f"Expected windows [N, {self.win}], got {tuple(x.shape)}")
        if not torch.isfinite(x).all():
            raise ValueError("Normalized windows contain NaN or Inf.")
        x = x.to(self.dev)
        cache = {}
        if "gasf" in tokens:
            cache["gasf"] = self._gaf(x, "gasf")
        if "gadf" in tokens:
            cache["gadf"] = self._gaf(x, "gadf")
        if "fusion" in tokens:
            cache["fusion"] = self.fusion_w * cache["gasf"] + (1.0 - self.fusion_w) * cache["gadf"]
        if "cwt" in tokens:
            cache["cwt"] = self._cwt(x)
        return torch.cat([cache[t] for t in tokens], dim=1).cpu()
