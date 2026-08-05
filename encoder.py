"""Pretrained CNN encoders that expose five coarse-to-fine feature maps.

All encoders return an ordered dictionary ``x1`` ... ``x5`` at strides
2, 4, 8, 16, and 32 respectively.  This common contract lets the decoder
use lateral skip connections independently of the selected encoder.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import (DenseNet121_Weights, DenseNet169_Weights, EfficientNet_B0_Weights, ResNet50_Weights,
                                densenet121, densenet169, efficientnet_b0, resnet50)


class FeatureEncoder(nn.Module):
    def __init__(self, name: str = "densenet121", pretrained: bool = True,
                 checkpoint: Optional[str | Path] = None):
        super().__init__()
        self.name = name
        if name == "densenet121":
            network = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features = network.features
            self.feature_channels = (64, 256, 512, 1024, 1024)
        elif name == "densenet169":
            network = densenet169(weights=DenseNet169_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features = network.features
            self.feature_channels = (64, 256, 512, 1280, 1664)
        elif name == "resnet50":
            network = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            self.conv1, self.bn1, self.relu, self.maxpool = network.conv1, network.bn1, network.relu, network.maxpool
            self.layer1, self.layer2, self.layer3, self.layer4 = network.layer1, network.layer2, network.layer3, network.layer4
            self.feature_channels = (64, 256, 512, 1024, 2048)
        elif name == "efficientnet_b0":
            network = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features = network.features
            self.feature_channels = (32, 24, 40, 112, 1280)
        else:
            raise ValueError("encoder must be one of: densenet121, densenet169, resnet50, efficientnet_b0")
        if checkpoint:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            state = payload.get("state_dict", payload.get("model_state_dict", payload)) if isinstance(payload, dict) else payload
            state = {key.removeprefix("module."): value for key, value in state.items()}
            missing, unexpected = self.load_state_dict(state, strict=False)
            print(f"Loaded encoder checkpoint {checkpoint} (missing={len(missing)}, unexpected={len(unexpected)}).")

    def _densenet_features(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        f = self.features
        x1 = f.relu0(f.norm0(f.conv0(x)))
        x = f.pool0(x1)
        x2 = f.denseblock1(x)
        x = f.transition1(x2)
        x3 = f.denseblock2(x)
        x = f.transition2(x3)
        x4 = f.denseblock3(x)
        x = f.transition3(x4)
        x5 = F.relu(f.norm5(f.denseblock4(x)), inplace=False)
        return OrderedDict((('x1', x1), ('x2', x2), ('x3', x3), ('x4', x4), ('x5', x5)))

    def _resnet_features(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        x1 = self.relu(self.bn1(self.conv1(x)))
        x2 = self.layer1(self.maxpool(x1))
        x3 = self.layer2(x2)
        x4 = self.layer3(x3)
        x5 = self.layer4(x4)
        return OrderedDict((('x1', x1), ('x2', x2), ('x3', x3), ('x4', x4), ('x5', x5)))

    def _efficientnet_features(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        # torchvision EfficientNet-B0 stages: 0=s2 stem, 2=s4, 3=s8,
        # 5=s16, and 8=s32 final convolution.
        x1 = self.features[0](x)
        x = self.features[1](x1)
        x2 = self.features[2](x)
        x3 = self.features[3](x2)
        x = self.features[4](x3)
        x4 = self.features[5](x)
        x = self.features[6](x4)
        x = self.features[7](x)
        x5 = self.features[8](x)
        return OrderedDict((('x1', x1), ('x2', x2), ('x3', x3), ('x4', x4), ('x5', x5)))

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        if self.name == "densenet121": return self._densenet_features(x)
        if self.name == "densenet169": return self._densenet_features(x)
        if self.name == "resnet50": return self._resnet_features(x)
        return self._efficientnet_features(x)


def build_encoder(name: str, pretrained: bool = True,
                  checkpoint: Optional[str | Path] = None) -> Tuple[FeatureEncoder, Tuple[int, int, int, int, int]]:
    encoder = FeatureEncoder(name, pretrained, checkpoint)
    return encoder, encoder.feature_channels
