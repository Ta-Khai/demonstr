"""
CNN-ViT hybrid reconstructed from Zhou et al., Sensors 24 (2024), 3967.

This is a paper-based reconstruction, NOT verified author code. Details the
paper states explicitly (stem, 3 CNN blocks, 4x4 patches -> 196x1024 tokens,
2/2/6 encoders, MLP ratio 4, class token before the last block, Eq. 9
modulation) are followed. Everything else is an assumption:

  * 8 attention heads, dropout 0.1, sqrt(d) scaling.
  * One Conv3x3/stride1/ReLU per CNN block (no BatchNorm).
  * M/B of Eq. 9 are learnable [heads, tokens, tokens] tensors per encoder,
    applied to the post-softmax matrix (M=1, B=0 at init, no renormalisation).
  * Eq. 8/9 omit the value aggregation; `@ V` is added.
  * CNN block i is patch-embedded and summed into the tokens right before
    transformer block i; the stem output feeds the first token sequence.

Project adaptation: the first stem convolutions accept 1 or 2 channels
(GASF / GADF / CWT or the GASF+GADF stack) instead of RGB, and `num_classes`
is free (4 CWRU classes in this project). Input size is fixed to 224x224.
"""

import torch
from torch import nn

IMAGE_SIZE = 224
STEM_CHANNELS = 64
GRID = 14  # 56 / 4 patches per side
NUM_TOKENS = GRID * GRID  # 196
EMBED_DIM = 1024  # 64 * 4 * 4


def _expect_shape(x, tail, name):
    if x.ndim != len(tail) + 1 or tuple(x.shape[1:]) != tuple(tail):
        raise ValueError(f"{name}: expected [B,{','.join(map(str, tail))}], got {tuple(x.shape)}")


class MultiScaleStem(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.paths = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(in_channels, STEM_CHANNELS, k, stride=2, padding=k // 2),
                nn.ReLU(),
                nn.MaxPool2d(3, stride=2, padding=1),
            )
            for k in (3, 5, 7)
        )

    def forward(self, x):
        _expect_shape(x, (self.in_channels, IMAGE_SIZE, IMAGE_SIZE), "stem input")
        return self.paths[0](x) + self.paths[1](x) + self.paths[2](x)


class CNNBlock(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(STEM_CHANNELS, STEM_CHANNELS, 3, stride=1, padding=1),
            nn.ReLU(),
        )


class PatchEmbedding(nn.Module):
    """4x4 patches, row-major grid, (64*4*4) -> 1024 linear map."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(EMBED_DIM, EMBED_DIM)

    def forward(self, x):
        b = x.shape[0]
        patches = x.reshape(b, STEM_CHANNELS, GRID, 4, GRID, 4).permute(0, 2, 4, 1, 3, 5)
        return self.projection(patches.reshape(b, NUM_TOKENS, EMBED_DIM))


class ModulatedAttention(nn.Module):
    """Assumed Eq. 9: (softmax(QK^T / sqrt(d)) * M + B) @ V."""

    def __init__(self, tokens, dim=EMBED_DIM, heads=8, dropout=0.1):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.M = nn.Parameter(torch.ones(heads, tokens, tokens))
        self.B = nn.Parameter(torch.zeros(heads, tokens, tokens))
        self.projection = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = ((q @ k.transpose(-2, -1)) * self.head_dim**-0.5).softmax(-1)
        attn = attn * self.M.unsqueeze(0) + self.B.unsqueeze(0)
        out = (attn @ v).transpose(1, 2).reshape(b, n, d)
        return self.dropout(self.projection(out))


class TransformerEncoder(nn.Module):
    def __init__(self, tokens, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(EMBED_DIM, eps=1e-6)
        self.attention = ModulatedAttention(tokens, dropout=dropout)
        self.norm2 = nn.LayerNorm(EMBED_DIM, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(EMBED_DIM, 4 * EMBED_DIM),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * EMBED_DIM, EMBED_DIM),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ZhouCNNViT(nn.Module):
    """stem(64@56x56) -> 3 CNN blocks + 4 patch embeddings -> encoders 2/2/6."""

    fidelity = "paper-based reconstruction"

    def __init__(self, in_channels: int = 1, num_classes: int = 4, dropout: float = 0.1):
        super().__init__()
        if in_channels < 1 or num_classes < 2:
            raise ValueError("in_channels >= 1 and num_classes >= 2 required")
        if not 0 <= dropout < 1:
            raise ValueError("Invalid dropout")
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.stem = MultiScaleStem(in_channels)
        self.cnn_blocks = nn.ModuleList(CNNBlock() for _ in range(3))
        self.patch_embeddings = nn.ModuleList(PatchEmbedding() for _ in range(4))
        self.position = nn.Parameter(torch.empty(1, NUM_TOKENS, EMBED_DIM))
        self.cls_token = nn.Parameter(torch.empty(1, 1, EMBED_DIM))
        self.cls_position = nn.Parameter(torch.empty(1, 1, EMBED_DIM))
        self.transformer_blocks = nn.ModuleList(
            nn.Sequential(*(TransformerEncoder(n, dropout) for _ in range(depth)))
            for n, depth in ((NUM_TOKENS, 2), (NUM_TOKENS, 2), (NUM_TOKENS + 1, 6))
        )
        self.head = nn.Sequential(nn.LayerNorm(EMBED_DIM, eps=1e-6), nn.Linear(EMBED_DIM, num_classes))
        self.apply(self._initialize)
        for p in (self.position, self.cls_token, self.cls_position):
            nn.init.trunc_normal_(p, std=0.02)

    @staticmethod
    def _initialize(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x):
        features = self.stem(x)
        tokens = self.patch_embeddings[0](features) + self.position
        for i, (cnn, transformer) in enumerate(zip(self.cnn_blocks, self.transformer_blocks)):
            features = cnn(features)
            tokens = tokens + self.patch_embeddings[i + 1](features)
            if i == 2:
                cls = (self.cls_token + self.cls_position).expand(x.shape[0], -1, -1)
                tokens = torch.cat((cls, tokens), dim=1)
            tokens = transformer(tokens)
        return self.head(tokens[:, 0])
