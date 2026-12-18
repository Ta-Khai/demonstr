"""
Attention modules attached to ResNet18 (experiment E2b).

Every variant appends one module after layer4: SE, CBAM or MHSA with 8 heads.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEModule(nn.Module):
    """Squeeze-and-Excitation (Hu et al., 2018)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.fc(x.mean(dim=(2, 3)))
        return x * scale[:, :, None, None]


class CBAM(nn.Module):
    """Channel attention followed by spatial attention (Woo et al., 2018)."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2)

    def forward(self, x):
        channel = torch.sigmoid(self.mlp(x.mean(dim=(2, 3))) + self.mlp(x.amax(dim=(2, 3))))
        x = x * channel[:, :, None, None]
        spatial = torch.cat([x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.spatial(spatial))


class MHSA2d(nn.Module):
    """Multi-head self-attention over the H*W positions of a feature map.

    Pre-LayerNorm + residual: x + MHSA(LN(x + pos)). A learnable positional
    embedding (7x7 for 224 input at layer4) is added to the attention input;
    it is interpolated if the feature map size differs.
    """

    def __init__(self, channels: int, heads: int, grid: int = 7):
        super().__init__()
        if channels % heads:
            raise ValueError(f"channels={channels} not divisible by heads={heads}")
        self.pos = nn.Parameter(torch.zeros(1, channels, grid, grid))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        pos = (
            self.pos
            if self.pos.shape[-2:] == (h, w)
            else F.interpolate(self.pos, size=(h, w), mode="bilinear", align_corners=False)
        )
        tokens = (x + pos).flatten(2).transpose(1, 2)  # [B, HW, C]
        normed = self.norm(tokens)
        out, _ = self.attn(normed, normed, normed, need_weights=False)
        tokens = tokens + out
        return tokens.transpose(1, 2).reshape(b, c, h, w)


# model name -> (module kind, heads)
ATTENTION_VARIANTS = {
    "ResNet18-SE": ("se", None),
    "ResNet18-CBAM": ("cbam", None),
    "ResNet18-MHSA-h8": ("mhsa", 8),
}


def _make_module(kind: str, channels: int, heads):
    if kind == "se":
        return SEModule(channels)
    if kind == "cbam":
        return CBAM(channels)
    return MHSA2d(channels, heads)


def attach_attention(resnet: nn.Module, variant: str) -> nn.Module:
    """Insert the variant's attention into a torchvision ResNet18 (in place)."""
    kind, heads = ATTENTION_VARIANTS[variant]
    resnet.layer4.append(_make_module(kind, 512, heads))
    return resnet
