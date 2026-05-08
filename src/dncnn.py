"""DnCNN: Beyond a Gaussian Denoiser (Zhang et al., TIP 2017).

A residual CNN that learns the noise residual: y = x + n,  net(y) ≈ n.
"""
from __future__ import annotations
import torch
import torch.nn as nn


class DnCNN(nn.Module):
    def __init__(self, depth: int = 17, n_channels: int = 64, image_channels: int = 1,
                 use_bn: bool = True):
        super().__init__()
        kernel_size = 3
        padding = 1
        layers = [
            nn.Conv2d(image_channels, n_channels, kernel_size, padding=padding, bias=True),
            nn.ReLU(inplace=True),
        ]
        for _ in range(depth - 2):
            layers.append(nn.Conv2d(n_channels, n_channels, kernel_size,
                                    padding=padding, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm2d(n_channels, eps=1e-4, momentum=0.95))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(n_channels, image_channels, kernel_size,
                                padding=padding, bias=True))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        # Predict noise residual; clean estimate = y - residual
        residual = self.net(y)
        return y - residual
