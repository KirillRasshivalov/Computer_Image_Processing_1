"""Архитектура: дообучение ResNet18 под два класса."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


def build_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


if __name__ == "__main__":
    network = build_model(num_classes=2, pretrained=False)
    dummy = torch.zeros(2, 3, 224, 224)
    print(tuple(network(dummy).shape), count_parameters(network))
