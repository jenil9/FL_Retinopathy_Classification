from __future__ import annotations

from typing import Optional

import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

from .datasets import NUM_CLASSES_4


def build_resnet18(num_classes: int = NUM_CLASSES_4, pretrained: bool = True) -> nn.Module:
    """
    Build a ResNet18 model with a configurable classifier head.

    By default uses ImageNet-1K weights and a 4-class output layer
    matching the collapsed DR labels.
    """
    if pretrained:
        weights: Optional[ResNet18_Weights] = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights)
    else:
        model = resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


