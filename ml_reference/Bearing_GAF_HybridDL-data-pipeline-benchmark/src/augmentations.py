"""Train-only augmentations for GAF/CWT tensors."""

import math
from typing import Any, Dict

import torch


def _random_erasing_legacy(x: torch.Tensor, scale_range):
    """Original behaviour: caller decides per BATCH; every image in the batch gets one erased box."""
    if x.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(x.shape)}")
    low, high = float(scale_range[0]), float(scale_range[1])
    if not (0 < low <= high < 1):
        raise ValueError("random_erasing.scale must satisfy 0 < min <= max < 1")
    out = x.clone()
    batch, _, height, width = out.shape
    for i in range(batch):
        area_ratio = torch.empty((), device=x.device).uniform_(low, high).item()
        aspect = torch.empty((), device=x.device).uniform_(0.5, 2.0).item()
        erase_h = max(1, min(height, int((height * width * area_ratio * aspect) ** 0.5)))
        erase_w = max(1, min(width, int((height * width * area_ratio / aspect) ** 0.5)))
        top = int(torch.randint(0, height - erase_h + 1, (), device=x.device).item())
        left = int(torch.randint(0, width - erase_w + 1, (), device=x.device).item())
        out[i, :, top : top + erase_h, left : left + erase_w] = 0.0
    return out


def random_erase_per_image(x: torch.Tensor, p: float, scale, ratio, value: float = 0.0):
    """Notebook (CWT_Moi.ipynb) behaviour: each image is erased with probability p, own box position/size."""
    if x.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(x.shape)}")
    B, _, H, W = x.shape
    dev = x.device

    def r():
        return torch.rand(B, device=dev)

    apply = r() < p
    area = H * W * (scale[0] + (scale[1] - scale[0]) * r())
    asp = torch.exp(math.log(ratio[0]) + (math.log(ratio[1]) - math.log(ratio[0])) * r())
    h = torch.sqrt(area * asp).round().clamp(1, H)
    w = torch.sqrt(area / asp).round().clamp(1, W)
    top = (r() * (H - h + 1)).floor()
    left = (r() * (W - w + 1)).floor()
    ys = torch.arange(H, device=dev).view(1, H, 1)
    xs = torch.arange(W, device=dev).view(1, 1, W)
    m = (
        (ys >= top.view(B, 1, 1))
        & (ys < (top + h).view(B, 1, 1))
        & (xs >= left.view(B, 1, 1))
        & (xs < (left + w).view(B, 1, 1))
        & apply.view(B, 1, 1)
    ).unsqueeze(1)
    return torch.where(m, torch.full_like(x, float(value)), x)


def apply_batch_augmentations(x: torch.Tensor, cfg: Dict[str, Any]):
    """Apply enabled augmentations to a training batch only. No implicit clipping.

    random_erasing options:
      per_image: false (default) -> legacy: whole-batch decision, scale default [0.02, 0.10]
      per_image: true            -> notebook style: per-image probability, ratio [0.3, 3.3], value 0.0,
                                    scale default [0.02, 0.2]
    """
    cfg = cfg or {}
    out = x
    noise = cfg.get("gaussian_noise", {})
    if noise.get("enabled", False) and torch.rand((), device=x.device).item() < float(noise.get("probability", 1.0)):
        std = float(noise.get("std", 0.02))
        if std < 0:
            raise ValueError("gaussian_noise.std must be >= 0")
        out = out + torch.randn_like(out) * std
        # CWT/GAF ranges depend on preprocessing. Clipping is opt-in, never assumed.
        if noise.get("clamp", False):
            clamp_range = noise.get("clamp_range", [-1.0, 1.0])
            out = out.clamp(float(clamp_range[0]), float(clamp_range[1]))

    erase = cfg.get("random_erasing", {})
    if erase.get("enabled", False):
        if erase.get("per_image", False):
            out = random_erase_per_image(
                out,
                float(erase.get("probability", 0.5)),
                tuple(erase.get("scale", (0.02, 0.2))),
                tuple(erase.get("ratio", (0.3, 3.3))),
                float(erase.get("value", 0.0)),
            )
        elif torch.rand((), device=x.device).item() < float(erase.get("probability", 0.0)):
            out = _random_erasing_legacy(out, erase.get("scale", [0.02, 0.10]))
    return out


def mixup_batch(x: torch.Tensor, y: torch.Tensor, cfg: Dict[str, Any]):
    """Return mixed inputs, paired labels and lambda."""
    alpha = float(cfg.get("alpha", 0.2))
    probability = float(cfg.get("probability", 1.0))
    if alpha <= 0 or x.size(0) < 2 or torch.rand((), device=x.device).item() >= probability:
        return x, y, y, 1.0
    concentration = torch.tensor(alpha, device=x.device)
    lam = float(torch.distributions.Beta(concentration, concentration).sample().item())
    permutation = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1.0 - lam) * x[permutation], y, y[permutation], lam
