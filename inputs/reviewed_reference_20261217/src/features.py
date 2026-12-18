"""
Composite feature extraction (port of the `GAF` class in CWT_Moi.ipynb) + training-time collate.

input_type = tokens gasf|gadf|fusion|cwt joined by '_' (one channel per token, in order), e.g.
    gasf_gadf_cwt -> [GASF, GADF, CWT]  (3 channels)

GAF fusion settings are configurable through `data.features`; all CWT settings are centralized in `data.cwt`
(any missing key falls back to the default used in the Kaggle notebook):

    data:
      features:
        fusion_w: 0.5                # fusion = w*GASF + (1-w)*GADF
      cwt:                           # the only place to configure CWT
        wavelet: cmor100-1
        variants: {...}
CWT is loaded by data_loader.py from the offline array matching data.cwt.wavelet.

Flat legacy keys remain accepted for backward compatibility.
Windows are expected already normalised per window to [-1, 1] (`*_win.npy` written by prepare_data.py).
GAF is computed inside the DataLoader collate. CWT is precomputed by prepare_data.py and loaded from the selected offline variant.
"""

from typing import Optional, Sequence

import numpy as np
import torch


FEATURE_NAMES = ("gasf", "gadf", "fusion", "cwt")


DEFAULTS = {
    "fusion_w": 0.5,
}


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
    """Non-overlapping PAA matrix, same segmentation as pyts."""
    b = np.linspace(0, n, out + 1).astype("int64")
    M = np.zeros((n, out), np.float64)
    for j in range(out):
        M[b[j] : b[j + 1], j] = 1.0 / (b[j + 1] - b[j])
    return M


def resolve_feature_cfg(feature_cfg: Optional[dict]) -> dict:
    """Flatten nested/flat user config into the keys of DEFAULTS (unknown keys are ignored)."""
    user = dict(feature_cfg or {})
    out = dict(DEFAULTS)
    if "fusion_w" in user:
        out["fusion_w"] = user["fusion_w"]
    for key in DEFAULTS:  # flat keys win
        if key in user:
            out[key] = user[key]
    return out


class FeatureExtractor:
    def __init__(
        self,
        window_size: int,
        image_size: int,
        feature_cfg: Optional[dict] = None,
        device: Optional[torch.device] = None,
    ):
        self.win, self.size = int(window_size), int(image_size)
        self.dev = device or torch.device("cpu")
        self.cfg = c = resolve_feature_cfg(feature_cfg)
        self.M = torch.from_numpy(paa_matrix(self.win, self.size)).float().to(self.dev)
        self.fusion_w = float(c["fusion_w"])
    def _gaf(self, x, kind):
        c = (x.float() @ self.M).clamp_(-1.0, 1.0)
        s = (1.0 - c * c).clamp_min_(0.0).sqrt_()
        if kind == "gasf":
            img = c[:, :, None] * c[:, None, :] - s[:, :, None] * s[:, None, :]
        else:
            img = s[:, :, None] * c[:, None, :] - c[:, :, None] * s[:, None, :]
        return img.unsqueeze(1)

    @torch.no_grad()
    def __call__(self, windows, input_type: str, precomputed_cwt: Optional[torch.Tensor] = None) -> torch.Tensor:
        tokens = parse_input_type(input_type)
        x = windows if isinstance(windows, torch.Tensor) else torch.as_tensor(np.asarray(windows, dtype=np.float32))
        x = x.float().to(self.dev)
        if x.ndim != 2 or x.shape[1] != self.win:
            raise ValueError(f"Expected windows [N, {self.win}], got {tuple(x.shape)}")
        if not torch.isfinite(x).all():
            raise ValueError("Normalized windows contain NaN or Inf.")
        cache = {}
        if "gasf" in tokens:
            cache["gasf"] = self._gaf(x, "gasf")
        if "gadf" in tokens:
            cache["gadf"] = self._gaf(x, "gadf")
        if "fusion" in tokens:
            cache["fusion"] = self.fusion_w * cache["gasf"] + (1.0 - self.fusion_w) * cache["gadf"]
        if "cwt" in tokens:
            if precomputed_cwt is None:
                raise ValueError(
                    "CWT must be precomputed by src/prepare_data.py and loaded from the selected data.cwt.wavelet file."
                )
            cache["cwt"] = precomputed_cwt.float().to(x.device)
        return torch.cat([cache[t] for t in tokens], dim=1)


class FeatureCollate:
    """DataLoader collate_fn: batch of ([window], label) -> ([B, n_tokens, H, W], [B]).

    Picklable (safe for num_workers > 0 on Windows); the extractor is built lazily in each worker. CWT is supplied as a precomputed tensor when present.
    """

    def __init__(self, input_type: str, window: int = 1024, image_size: int = 224, feature_cfg: Optional[dict] = None):
        parse_input_type(input_type)
        self.input_type, self.window, self.image_size = input_type, int(window), int(image_size)
        self.feature_cfg = dict(feature_cfg or {})
        self._extractor = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_extractor"] = None
        return state

    def __call__(self, batch: Sequence):
        if self._extractor is None:
            self._extractor = FeatureExtractor(self.window, self.image_size, self.feature_cfg)
        windows = torch.stack([item[0] for item in batch])
        if len(batch[0]) == 3:
            precomputed_cwt = torch.stack([item[1] for item in batch])
            labels = torch.stack([item[2] for item in batch])
        else:
            precomputed_cwt = None
            labels = torch.stack([item[1] for item in batch])
        return self._extractor(windows, self.input_type, precomputed_cwt=precomputed_cwt), labels
