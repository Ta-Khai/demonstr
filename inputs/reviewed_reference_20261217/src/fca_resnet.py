"""
Fca-ResNet: ResNet-34 with Frequency Channel Attention (Fca) embedded in every residual block.

Wei, L., Peng, X., Cao, Y. (2024). "Rolling bearing fault diagnosis based on Gramian angular difference
field and improved channel attention model." PeerJ Computer Science, 10:e1807. doi:10.7717/peerj-cs.1807

What the paper states (and this file follows)
  * Base network: 34-layer ResNet (blocks 3-4-6-3), 224x224x3 input, first layer 7x7/64 stride 2, 3x3 max
    pooling stride 2, 3x3 kernels in the stages (56x56x64 -> 28x28x128 -> 14x14x256 -> 7x7x512), average
    pooling, fully-connected layer, softmax (Table 1).
  * Fca module (Eq. 5-10, Fig. 3): channels are split into n groups, every group is assigned one 2-D DCT
    frequency component [u, v] (squeeze), the concatenated vector goes through FC -> ReLU -> FC -> Sigmoid
    (excitation) and rescales the feature map. Fca modules are embedded in the convolutional blocks of the
    stages ("Fca x1 ... Fca x4" in Table 1 = one Fca per residual block).
  * Input: GADF image rendered as an RGB three-channel image.
  * Training (Table 3): batch 32, cross-entropy, Adam, lr 0.001, 300 epochs.

Assumptions (the paper does not give them)  ->  FcaNet defaults (Qin et al., ICCV 2021)
  * Frequency components: "top16" selection, reduction ratio 16, DCT filters normalised as in the public
    FcaNet code; the [u, v] indices below were written from memory of that code, check them against
    github.com/cfzd/FcaNet if an exact match matters. The reference grid is 7x7, scaled by dct_size // 7.
  * Fca position: on the residual branch after the second BatchNorm and before the skip addition
    (same place as SE-ResNet / FcaNet-ResNet).
  * RGB rendering: a fixed "jet" colour map applied to GADF in [-1, 1] (-> value (g + 1) / 2), then rescaled to
    [-1, 1]. The paper only says "RGB three-channel fault images". With 1 input channel (input_type = gadf) the
    colour map is applied inside the model; a 3-channel input is used as it is.
  * Head: global average pooling -> Linear(512, num_classes) (Table 1 lists the 1000-way ImageNet head
    followed by a 10-way softmax; here the head is replaced by the number of classes of the project).
  * The paper's description is the standard Fca module; no further "improvement" is specified.
  * Training from scratch (no ImageNet weights).
"""

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import BasicBlock, ResNet

# Frequency indices of the public FcaNet implementation (7x7 reference grid, first n entries = "top-n").
_TOP_X = [0, 0, 6, 0, 0, 1, 1, 4, 5, 1, 3, 0, 0, 0, 3, 2, 4, 6, 3, 5, 5, 2, 6, 5, 5, 3, 3, 4, 2, 2, 6, 1]
_TOP_Y = [0, 1, 0, 5, 2, 0, 2, 0, 0, 6, 0, 4, 6, 3, 5, 2, 6, 3, 3, 3, 5, 1, 1, 2, 4, 2, 1, 1, 3, 0, 5, 3]

# Feature-map size of every stage for a 224x224 input (Table 1 of the paper).
_DCT_SIZE = {64: 56, 128: 28, 256: 14, 512: 7}


def get_freq_indices(method: str = "top16") -> Tuple[List[int], List[int]]:
    if not (method.startswith("top") and method[3:].isdigit() and int(method[3:]) in (1, 2, 4, 8, 16, 32)):
        raise ValueError(f"Unsupported frequency selection '{method}'. Use top1/top2/top4/top8/top16/top32.")
    n = int(method[3:])
    return _TOP_X[:n], _TOP_Y[:n]


def _dct_basis(size: int, freq: int) -> torch.Tensor:
    """1-D DCT-II basis vector (normalised as in FcaNet): cos(pi f (i + 0.5) / N) / sqrt(N), x sqrt(2) if f > 0."""
    pos = torch.arange(size, dtype=torch.float64)
    basis = torch.cos(math.pi * freq * (pos + 0.5) / size) / math.sqrt(size)
    return basis if freq == 0 else basis * math.sqrt(2.0)


def build_dct_filter(height: int, width: int, mapper_x: List[int], mapper_y: List[int], channels: int) -> torch.Tensor:
    """[C, H, W] weights: channel group i uses the 2-D DCT component (mapper_x[i], mapper_y[i])."""
    groups = len(mapper_x)
    if channels % groups:
        raise ValueError(f"channels ({channels}) must be divisible by the number of frequency groups ({groups}).")
    per_group = channels // groups
    weight = torch.zeros(channels, height, width, dtype=torch.float64)
    for i, (u, v) in enumerate(zip(mapper_x, mapper_y)):
        weight[i * per_group : (i + 1) * per_group] = torch.outer(_dct_basis(height, u), _dct_basis(width, v))
    return weight.float()


class MultiSpectralAttention(nn.Module):
    """Fca layer (Eq. 8-10): DCT squeeze per channel group, FC-ReLU-FC-Sigmoid excitation, channel rescaling."""

    def __init__(self, channels: int, dct_size: int, reduction: int = 16, freq_sel: str = "top16"):
        super().__init__()
        mapper_x, mapper_y = get_freq_indices(freq_sel)
        scale = max(dct_size // 7, 1)  # indices are defined on a 7x7 grid
        mapper_x = [x * scale for x in mapper_x]
        mapper_y = [y * scale for y in mapper_y]
        self.dct_size = dct_size
        self.register_buffer("dct_weight", build_dct_filter(dct_size, dct_size, mapper_x, mapper_y, channels))
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 1), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 1), channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        pooled = x if (h, w) == (self.dct_size, self.dct_size) else F.adaptive_avg_pool2d(x, self.dct_size)
        freq = (pooled * self.dct_weight).sum(dim=(2, 3))  # squeeze: Freq vector, [B, C]
        scale = self.fc(freq).view(b, c, 1, 1)  # excitation: S
        return x * scale  # F_scale


class FcaBasicBlock(BasicBlock):
    """ResNet BasicBlock with Fca on the residual branch (after the 2nd BatchNorm, before the skip addition)."""

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1, base_width=64, dilation=1, norm_layer=None):
        super().__init__(inplanes, planes, stride, downsample, groups, base_width, dilation, norm_layer)
        self.fca = MultiSpectralAttention(planes, _DCT_SIZE[planes])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.fca(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class JetColormap(nn.Module):
    """Fixed (non-learnable) 'jet' colour map: GADF [B, 1, H, W] in [-1, 1] -> RGB [B, 3, H, W] in [-1, 1]."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = (x.clamp(-1.0, 1.0) + 1.0) * 0.5
        red = (1.5 - (4.0 * v - 3.0).abs()).clamp(0.0, 1.0)
        green = (1.5 - (4.0 * v - 2.0).abs()).clamp(0.0, 1.0)
        blue = (1.5 - (4.0 * v - 1.0).abs()).clamp(0.0, 1.0)
        return torch.cat([red, green, blue], dim=1) * 2.0 - 1.0


class FcaResNet34(nn.Module):
    """ResNet-34 (3-4-6-3) with Fca in every block. Input: GADF [B, 1, 224, 224] (coloured inside) or [B, 3, 224, 224]."""

    fidelity = "paper reconstruction (Wei et al., PeerJ CS 2024) + FcaNet defaults for unspecified details"

    def __init__(self, in_channels: int = 1, num_classes: int = 4):
        super().__init__()
        if in_channels not in (1, 3):
            raise ValueError(f"Fca-ResNet34 expects a 1-channel GADF image (coloured inside) or 3 channels, got {in_channels}.")
        self.colormap = JetColormap() if in_channels == 1 else nn.Identity()
        self.net = ResNet(FcaBasicBlock, [3, 4, 6, 3], num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.colormap(x))
