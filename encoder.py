"""Interchangeable pretrained CNN encoders for monocular-depth experiments."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import (DenseNet121_Weights, EfficientNet_B0_Weights, ResNet50_Weights,
                                densenet121, efficientnet_b0, resnet50)


class FeatureEncoder(nn.Module):
    def __init__(self, name: str = "densenet121", pretrained: bool = True, checkpoint: Optional[str | Path] = None):
        super().__init__()
        self.name = name
        if name == "densenet121":
            network = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features, self.out_channels, self._final_relu = network.features, 1024, True
        elif name == "resnet50":
            network = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            self.features = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool,
                                          network.layer1, network.layer2, network.layer3, network.layer4)
            self.out_channels = 2048
            self._final_relu = False
        elif name == "efficientnet_b0":
            network = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features, self.out_channels = network.features, 1280
            self._final_relu = False
        else:
            raise ValueError("encoder must be one of: densenet121, resnet50, efficientnet_b0")
        if checkpoint:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            state = payload.get("state_dict", payload.get("model_state_dict", payload)) if isinstance(payload, dict) else payload
            state = {key.removeprefix("module."): value for key, value in state.items()}
            missing, unexpected = self.load_state_dict(state, strict=False)
            print(f"Loaded encoder checkpoint {checkpoint} (missing={len(missing)}, unexpected={len(unexpected)}).")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return F.relu(x, inplace=False) if self._final_relu else x


def build_encoder(name: str, pretrained: bool = True, checkpoint: Optional[str | Path] = None) -> Tuple[FeatureEncoder, int]:
    encoder = FeatureEncoder(name, pretrained, checkpoint)
    return encoder, encoder.out_channels
