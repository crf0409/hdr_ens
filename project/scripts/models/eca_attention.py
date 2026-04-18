"""
ECA (Efficient Channel Attention) Module
Ref: Wang et al., "ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks", CVPR 2020

Key innovation: Uses 1D convolution instead of FC layers to capture local cross-channel interaction.
Adaptive kernel size based on channel dimension.
"""

import math
import torch
import torch.nn as nn


class ECABlock(nn.Module):
    """
    Efficient Channel Attention Block

    Unlike SE block which uses FC layers with reduction ratio,
    ECA uses 1D convolution with adaptive kernel size to capture
    local cross-channel interaction without dimensionality reduction.

    Kernel size is computed as: k = |log2(C)/gamma + b/gamma|_odd

    Args:
        channels: Number of input channels
        gamma: Coefficient for kernel size calculation (default: 2)
        b: Bias for kernel size calculation (default: 1)
    """

    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()

        # Adaptive kernel size based on channel dimension
        # k = |log2(C)/gamma + b/gamma|_odd
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1  # Ensure odd number
        k = max(3, k)  # Minimum kernel size of 3

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Attention-weighted tensor of shape (B, C, H, W)
        """
        b, c, h, w = x.size()

        # Global average pooling: (B, C, H, W) -> (B, C, 1, 1)
        y = self.avg_pool(x)

        # Reshape for 1D conv: (B, C, 1, 1) -> (B, 1, C)
        y = y.view(b, 1, c)

        # 1D convolution to capture local cross-channel interaction
        y = self.conv(y)

        # Sigmoid activation
        y = self.sigmoid(y)

        # Reshape back: (B, 1, C) -> (B, C, 1, 1)
        y = y.view(b, c, 1, 1)

        # Scale input features
        return x * y.expand_as(x)


class ECABasicBlock(nn.Module):
    """
    Basic residual block with ECA attention

    Conv -> BN -> ReLU -> Conv -> BN -> ECA -> Add -> ReLU
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.eca = ECABlock(out_channels)

        # Shortcut
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # Apply ECA attention
        out = self.eca(out)

        out += identity
        out = self.relu(out)

        return out


if __name__ == "__main__":
    # Test ECA module
    print("Testing ECA Attention Module")
    print("=" * 50)

    # Test with different channel sizes
    for channels in [64, 128, 256, 512, 1024, 2048]:
        x = torch.randn(2, channels, 32, 32)
        eca = ECABlock(channels)
        out = eca(x)

        # Calculate kernel size
        t = int(abs((math.log2(channels) + 1) / 2))
        k = t if t % 2 else t + 1
        k = max(3, k)

        num_params = sum(p.numel() for p in eca.parameters())
        print(f"  Channels: {channels:4d}, Kernel: {k}, Params: {num_params:4d}, "
              f"Shape: {x.shape} -> {out.shape}")

    print("\nTesting ECA Basic Block")
    print("=" * 50)
    x = torch.randn(2, 256, 32, 32)
    block = ECABasicBlock(256, 256)
    out = block(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")
