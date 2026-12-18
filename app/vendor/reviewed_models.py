"""
Backbone registry for CWRU bearing fault diagnosis.

Supported 2D benchmark backbones:
  VGG16, ResNet18, ResNet50, EfficientNet-B0, MobileNetV3-Large-1.0
Hybrid model (paper reconstruction, Zhou et al. 2024):
  Zhou-CNN-ViT
Paper baselines of the summary experiment (reconstructions, see the module docstrings):
  WDCNN          (raw 1D, Zhang et al. 2017, src/wdcnn.py)          -> data.input_type = raw1d
  Fca-ResNet34   (GADF image, Wei et al. 2024, src/fca_resnet.py)   -> data.input_type = gadf (or 3 channels)

All backbones accept 1-channel inputs (GASF/GADF/CWT) and 2-channel inputs
(GASF+GADF stack). The classifier is replaced with `num_classes`.

The existing ResNet18 weighted-sum and dual-branch GAF fusion variants are
preserved for backward compatibility.
"""

import logging
from typing import Dict, Optional, Type

import torch
import torch.nn as nn
from torchvision import models

from .registry import GAF_FUSION_INPUT_TYPES, INPUT_TYPE_LABELS, composite_channels, is_composite_input_type
from .zhou_cnn_vit import ZhouCNNViT
from .wdcnn import WDCNN
from .fca_resnet import FcaResNet34
from .attention_modules import ATTENTION_VARIANTS, attach_attention

logger = logging.getLogger(__name__)

FEATURE_DIM = 512


class BasicBlock1D(nn.Module):
    """1D counterpart of the standard ResNet BasicBlock."""

    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.downsample = None
        if stride != 1 or in_channels != channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet1D18(nn.Module):
    """ResNet-18 depth adapted to raw 1D vibration windows (Conv1D)."""

    def __init__(self, in_channels: int = 1, num_classes: int = 4):
        super().__init__()
        self.inplanes = 64
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(64, blocks=2, stride=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, stride=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, channels: int, blocks: int, stride: int):
        layers = [BasicBlock1D(self.inplanes, channels, stride)]
        self.inplanes = channels
        layers.extend(BasicBlock1D(self.inplanes, channels) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


class ResNet18(nn.Module):
    """Backward-compatible ResNet18 wrapper used by existing fusion variants."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: Optional[int] = 4,
        pretrained: bool = False,
    ):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        backbone.conv1 = _adapt_input_conv(backbone.conv1, in_channels, pretrained=pretrained)
        backbone.fc = nn.Identity() if num_classes is None else nn.Linear(backbone.fc.in_features, num_classes)
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class ResNet18WeightedSum(nn.Module):
    """Learnable weighted fusion of GASF and GADF, followed by ResNet18."""

    def __init__(self, num_classes: int = 4, pretrained: bool = False):
        super().__init__()
        self.alpha_logit = nn.Parameter(torch.zeros(1))
        self.backbone = ResNet18(in_channels=1, num_classes=num_classes, pretrained=pretrained)

    @property
    def alpha(self) -> float:
        return float(torch.sigmoid(self.alpha_logit.detach()).item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(self.alpha_logit)
        fused = alpha * x[:, 0:1] + (1.0 - alpha) * x[:, 1:2]
        return self.backbone(fused)


class ResNet18DualBranch(nn.Module):
    """Two independent ResNet18 branches for GASF and GADF."""

    def __init__(self, num_classes: int = 4, pretrained: bool = False):
        super().__init__()
        self.branch_gasf = ResNet18(in_channels=1, num_classes=None, pretrained=pretrained)
        self.branch_gadf = ResNet18(in_channels=1, num_classes=None, pretrained=pretrained)
        self.classifier = nn.Linear(2 * FEATURE_DIM, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_gasf = self.branch_gasf(x[:, 0:1])
        feat_gadf = self.branch_gadf(x[:, 1:2])
        return self.classifier(torch.cat([feat_gasf, feat_gadf], dim=1))


def _adapt_input_conv(conv: nn.Conv2d, in_channels: int, pretrained: bool = False) -> nn.Conv2d:
    """Replace the first convolution to accept 1 or 2 channels."""
    if in_channels == conv.in_channels:
        return conv

    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    )
    if pretrained:
        with torch.no_grad():
            mean_weight = conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight.copy_(mean_weight.repeat(1, in_channels, 1, 1) * (conv.in_channels / in_channels))
            if conv.bias is not None:
                new_conv.bias.copy_(conv.bias)
    return new_conv


def _build_torchvision_backbone(
    model_name: str,
    in_channels: int,
    num_classes: int,
    pretrained: bool,
) -> nn.Module:
    """Construct one torchvision architecture with adapted input/head layers."""
    if model_name == "VGG16":
        weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.vgg16(weights=weights)
        model.features[0] = _adapt_input_conv(model.features[0], in_channels, pretrained)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)

    elif model_name == "ResNet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.conv1 = _adapt_input_conv(model.conv1, in_channels, pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name in ATTENTION_VARIANTS:  # Experiment 6: ResNet18 + attention
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.conv1 = _adapt_input_conv(model.conv1, in_channels, pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        attach_attention(model, model_name)  # new layers stay randomly initialised

    elif model_name == "ResNet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.conv1 = _adapt_input_conv(model.conv1, in_channels, pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == "EfficientNet-B0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        first_conv = model.features[0][0]
        model.features[0][0] = _adapt_input_conv(first_conv, in_channels, pretrained)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)

    elif model_name == "MobileNetV3-Large-1.0":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        first_conv = model.features[0][0]
        model.features[0][0] = _adapt_input_conv(first_conv, in_channels, pretrained)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)

    else:
        raise ValueError(f"Unsupported backbone: {model_name}")

    return model


class TorchvisionBackbone(nn.Module):
    """Common wrapper for the five benchmark architectures."""

    def __init__(
        self,
        name: str,
        in_channels: int,
        num_classes: int,
        pretrained: bool = False,
    ):
        super().__init__()
        self.name = name
        self.backbone = _build_torchvision_backbone(
            model_name=name,
            in_channels=in_channels,
            num_classes=num_classes,
            pretrained=pretrained,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


MODELS: Dict[str, Type[nn.Module]] = {
    "VGG16": TorchvisionBackbone,
    "ResNet18": TorchvisionBackbone,
    "ResNet50": TorchvisionBackbone,
    "EfficientNet-B0": TorchvisionBackbone,
    "MobileNetV3-Large-1.0": TorchvisionBackbone,
    "Zhou-CNN-ViT": ZhouCNNViT,
    "ResNet1D-18": ResNet1D18,
    "WDCNN": WDCNN,
    "Fca-ResNet34": FcaResNet34,
    **{name: TorchvisionBackbone for name in ATTENTION_VARIANTS},
}

RAW1D_MODELS = ("ResNet1D-18", "WDCNN")  # models that only accept data.input_type = 'raw1d'


# input_type -> (architecture mode, number of input channels)
INPUT_ARCHITECTURE = {
    "raw1d": ("1d", 1),
    "gasf": ("single", 1),
    "gadf": ("single", 1),
    "cwt": ("single", 1),
    "gasf_gadf_stack": ("single", 2),
    "gasf_gadf_wsum": ("wsum", 2),
    "gasf_gadf_dual": ("dual", 2),
}

assert set(INPUT_ARCHITECTURE) == set(INPUT_TYPE_LABELS) | {"raw1d"}
assert GAF_FUSION_INPUT_TYPES <= set(INPUT_ARCHITECTURE)


def resolve_input_architecture(input_type: str):
    """(architecture mode, in_channels) for legacy and composite (Kaggle-style) input types."""
    if input_type in INPUT_ARCHITECTURE:
        return INPUT_ARCHITECTURE[input_type]
    if is_composite_input_type(input_type):
        return ("single", composite_channels(input_type))
    raise ValueError(
        f"Unknown input_type '{input_type}'. Valid options: {sorted(INPUT_ARCHITECTURE)} "
        f"or tokens gasf|gadf|fusion|cwt joined by '_' (e.g. gasf_gadf_cwt)"
    )


def build_model(cfg: dict) -> nn.Module:
    """Build the selected backbone using model.name and data.input_type."""
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    model_name = model_cfg.get("name")
    input_type = data_cfg.get("input_type", "gasf_gadf_stack")
    pretrained = bool(model_cfg.get("pretrained", False))

    if not model_name:
        raise ValueError("Model name must be specified in config['model']['name'].")
    if model_name not in MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Available: {list(MODELS)}")

    num_classes = len(cfg.get("labels", {"Normal": 0, "B": 1, "IR": 2, "OR": 3}))
    architecture, in_channels = resolve_input_architecture(input_type)

    # These two fusion strategies were implemented specifically with ResNet18.
    if architecture == "1d":
        if model_name not in RAW1D_MODELS:
            raise ValueError(f"input_type='raw1d' requires model.name in {RAW1D_MODELS}.")
        if pretrained:
            logger.warning("%s has no ImageNet weights; pretrained=True is ignored.", model_name)
        if model_name == "WDCNN":
            model = WDCNN(in_channels=1, num_classes=num_classes, window_size=int(data_cfg.get("window_size", 1024)))
        else:
            model = ResNet1D18(in_channels=1, num_classes=num_classes)
    elif model_name in RAW1D_MODELS:
        raise ValueError(f"{model_name} only accepts data.input_type='raw1d'.")
    elif architecture in {"wsum", "dual"}:
        if model_name != "ResNet18":
            raise ValueError(
                f"input_type='{input_type}' currently supports only "
                "'ResNet18'. Use gasf, gadf, cwt, or gasf_gadf_stack "
                "for the backbone benchmark."
            )
        if architecture == "wsum":
            model = ResNet18WeightedSum(num_classes, pretrained)
        else:
            model = ResNet18DualBranch(num_classes, pretrained)
    elif model_name == "Fca-ResNet34":
        if architecture != "single" or in_channels not in (1, 3):
            raise ValueError(
                "Fca-ResNet34 needs a 1-channel image (use input_type='gadf', coloured inside the model) "
                f"or a 3-channel input; got input_type='{input_type}' ({in_channels} channels)."
            )
        if pretrained:
            logger.warning("Fca-ResNet34 has no pretrained weights; ignoring pretrained=True.")
        model = FcaResNet34(in_channels=in_channels, num_classes=num_classes)
    elif model_name == "Zhou-CNN-ViT":
        if pretrained:
            logger.warning("Zhou-CNN-ViT has no pretrained weights; ignoring pretrained=True.")
        model = ZhouCNNViT(
            in_channels=in_channels,
            num_classes=num_classes,
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    else:
        model = TorchvisionBackbone(
            name=model_name,
            in_channels=in_channels,
            num_classes=num_classes,
            pretrained=pretrained,
        )

    logger.info(
        "Built model: %s | feature: %s | architecture: %s | input_channels: %d | num_classes: %d | pretrained: %s",
        model_name,
        INPUT_TYPE_LABELS[input_type],
        type(model).__name__,
        in_channels,
        num_classes,
        pretrained,
    )
    return model


if __name__ == "__main__":
    from utils import setup_system

    config, device, _ = setup_system(module_name="models_test", use_wandb=False)
    for model_name in MODELS:
        for input_type, (_, channels) in INPUT_ARCHITECTURE.items():
            if input_type in {"gasf_gadf_wsum", "gasf_gadf_dual"}:
                continue
            if input_type == "raw1d" and model_name not in RAW1D_MODELS:
                continue
            if input_type != "raw1d" and model_name in RAW1D_MODELS:
                continue
            if model_name == "Fca-ResNet34" and channels not in (1, 3):
                continue
            cfg_copy = dict(config)
            cfg_copy["model"] = {
                "name": model_name,
                "pretrained": False,
            }
            cfg_copy["data"] = dict(config["data"])
            cfg_copy["data"]["input_type"] = input_type
            model = build_model(cfg_copy).to(device)
            if input_type == "raw1d":
                x = torch.randn(2, 1, int(config["data"].get("window_size", 1024)), device=device)
            else:
                x = torch.randn(2, channels, 224, 224, device=device)
            with torch.no_grad():
                y = model(x)
            params = sum(p.numel() for p in model.parameters()) / 1e6
            logger.info(
                "%s | %s | input=%s | output=%s | params=%.2fM",
                model_name,
                input_type,
                tuple(x.shape),
                tuple(y.shape),
                params,
            )

