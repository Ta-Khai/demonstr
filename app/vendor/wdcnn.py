"""
WDCNN: Deep Convolutional Neural Network with Wide First-layer Kernels.

Zhang, W., Peng, G., Li, C., Chen, Y., Zhang, Z. (2017). "A New Deep Learning Model for Fault Diagnosis
with Good Anti-Noise and Domain Adaptation Ability on Raw Vibration Signals." Sensors, 17(2), 425.
doi:10.3390/s17020425

Architecture (paper, Table 2; five conv+pool stages, one hidden FC layer, softmax output):

    No.  Layer           Kernel/Stride   Kernels   Output (2048-sample input)   Padding
     1   Convolution1    64x1 / 16x1       16      128 x 16                     yes
     2   Pooling1         2x1 / 2x1        16       64 x 16                     no
     3   Convolution2     3x1 / 1x1        32       64 x 32                     yes
     4   Pooling2         2x1 / 2x1        32       32 x 32                     no
     5   Convolution3     3x1 / 1x1        64       32 x 64                     yes
     6   Pooling3         2x1 / 2x1        64       16 x 64                     no
     7   Convolution4     3x1 / 1x1        64       16 x 64                     yes
     8   Pooling4         2x1 / 2x1        64        8 x 64                     no
     9   Convolution5     3x1 / 1x1        64        6 x 64                     no
    10   Pooling5         2x1 / 2x1        64        3 x 64                     no
    11   Fully-connected  100
    12   Softmax          num_classes (10 in the paper, 4 in this project)

Max pooling, ReLU, Batch Normalization right after every convolution and after the fully-connected layer
(before the activation), no dropout, no regularisation term in the loss, Adam optimiser, cross-entropy.

Differences from the paper that come from this project (not from the model definition):
  * The paper feeds 2048-sample segments; this project cuts 1024-sample windows (data.window_size) so every
    model is trained and tested on the same windows. With "same" padding in the first layer
    (padding = 24 for a 64-wide kernel and stride 16) every stage keeps its paper size ratio, so the
    flattened vector has 64 values (1024 input) instead of 192 (2048 input). The size is derived from
    `window_size`, nothing is hard-coded.
  * Windows are normalised to [-1, 1] per window by the shared data pipeline (the paper only says the input
    is a "normalized" segment).
  * AdaBN (domain adaptation, Section 3.3 of the paper) is NOT part of the model and is not used: the
    comparison of this project is about robustness to noise without access to test statistics.
"""

import torch
import torch.nn as nn


class WDCNN(nn.Module):
    """Raw 1D signal [B, 1, window] -> logits [B, num_classes]."""

    fidelity = "paper reconstruction (Zhang et al., Sensors 2017, Table 2)"

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,
        window_size: int = 1024,
        first_kernel: int = 64,
        first_stride: int = 16,
        hidden: int = 100,
    ):
        super().__init__()
        if window_size % first_stride:
            raise ValueError(f"window_size ({window_size}) must be divisible by the first stride ({first_stride}).")
        first_padding = (first_kernel - first_stride) // 2  # "same" padding of the paper (24 for 64/16)

        def block(c_in, c_out, kernel, stride=1, padding=0):
            return nn.Sequential(
                nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=padding),
                nn.BatchNorm1d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2, 2),
            )

        self.features = nn.Sequential(
            block(in_channels, 16, first_kernel, first_stride, first_padding),  # Conv1 + Pool1
            block(16, 32, 3, 1, 1),  # Conv2 + Pool2
            block(32, 64, 3, 1, 1),  # Conv3 + Pool3
            block(64, 64, 3, 1, 1),  # Conv4 + Pool4
            block(64, 64, 3, 1, 0),  # Conv5 (no padding) + Pool5
        )
        with torch.no_grad():
            was_training = self.features.training
            self.features.eval()
            flat = self.features(torch.zeros(1, in_channels, window_size)).numel()
            self.features.train(was_training)
        if flat < 1:
            raise ValueError(f"window_size={window_size} is too short for WDCNN.")
        self.flat_features = int(flat)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flat_features, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),  # softmax is applied by the cross-entropy loss
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
