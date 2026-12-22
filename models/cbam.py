"""CBAM (Convolutional Block Attention Module) for YOLOv8.

The module is deliberately dependency-free except for PyTorch so that it can be
registered into Ultralytics' ``parse_model`` namespace at training time.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """Shared-MLP channel attention with average and max pooling."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, channels // max(1, reduction))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )
        # Start close to an identity gate (sigmoid(2.0) ~= 0.88) so that loading
        # ImageNet/COCO features into the backbone does not immediately halve
        # the feature magnitude. The gate remains fully learnable.
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.constant_(self.mlp[2].bias, 2.0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(self.avg_pool(x))
        max_value = self.mlp(self.max_pool(x))
        return self.sigmoid(avg + max_value)


class SpatialAttention(nn.Module):
    """7x7 spatial attention over channel-wise average and max maps."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=True)
        nn.init.zeros_(self.conv.weight)
        nn.init.constant_(self.conv.bias, 2.0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        max_value = x.max(dim=1, keepdim=True).values
        return self.sigmoid(self.conv(torch.cat([avg, max_value], dim=1)))


class CBAM(nn.Module):
    """Serial channel-then-spatial attention.

    Args:
        channels: Number of input (and output) feature channels.
        reduction: Channel bottleneck ratio.
        kernel_size: Spatial attention kernel size, usually 7.
    """

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_attention(x)
        return x * self.spatial_attention(x)


def register_cbam() -> None:
    """Expose CBAM to the global namespace used by Ultralytics' YAML parser.

    A custom attention layer is not part of Ultralytics' built-in module list.
    When YAML is parsed, ``parse_model`` resolves unknown module names with
    ``globals()``. Importing this function before constructing ``YOLO`` keeps the
    change local to the current Python process instead of editing site-packages.
    """

    import ultralytics.nn.modules as modules
    import ultralytics.nn.tasks as tasks

    modules.CBAM = CBAM
    tasks.CBAM = CBAM
