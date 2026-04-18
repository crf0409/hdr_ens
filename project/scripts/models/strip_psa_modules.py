"""
Strip Pooling and Polarized Self-Attention Modules

Includes:
- Strip Pooling: Horizontal and vertical strip pooling for long-range dependencies
- PSA (Polarized Self-Attention): Channel-only and spatial-only polarized attention

References:
- Strip Pooling: Hou et al., "Strip Pooling: Rethinking Spatial Pooling for Scene Parsing", CVPR 2020
- PSA: Liu et al., "Polarized Self-Attention: Towards High-quality Pixel-wise Regression", 2021
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List


class StripPooling(nn.Module):
    """
    Strip Pooling Module

    Uses horizontal and vertical strip pooling to capture long-range dependencies
    while preserving local details. Particularly effective for:
    - Roads (linear structures)
    - Building boundaries
    - Parking lot edges

    Structure:
    - Horizontal strip: AdaptiveAvgPool2d((pool_h, 1)) captures vertical context
    - Vertical strip: AdaptiveAvgPool2d((1, pool_w)) captures horizontal context
    - Global pooling for overall context
    - Fusion of all three branches

    Args:
        in_channels: Number of input channels
        pool_size: Tuple of (height, width) for strip pooling
        inter_channels: Intermediate channels (default: in_channels // 2)
    """

    def __init__(self, in_channels: int, pool_size: Tuple[int, int] = (20, 12),
                 inter_channels: int = None):
        super().__init__()

        if inter_channels is None:
            inter_channels = in_channels // 2

        self.pool_h, self.pool_w = pool_size

        # Horizontal strip pooling (pools width, keeps height info)
        self.pool_horizontal = nn.AdaptiveAvgPool2d((self.pool_h, 1))

        # Vertical strip pooling (pools height, keeps width info)
        self.pool_vertical = nn.AdaptiveAvgPool2d((1, self.pool_w))

        # Transform after horizontal pooling
        self.conv_h = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True)
        )

        # Transform after vertical pooling
        self.conv_w = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True)
        )

        # Fusion of horizontal and vertical
        self.conv_fusion = nn.Sequential(
            nn.Conv2d(inter_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels)
        )

        # Global average pooling branch for overall context
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels)
        )

        # Final output convolution
        self.conv_out = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Enhanced tensor with long-range dependencies
        """
        _, _, h, w = x.size()

        # Horizontal strip pooling
        x_h = self.pool_horizontal(x)  # (B, C, pool_h, 1)
        x_h = self.conv_h(x_h)  # (B, inter_c, pool_h, 1)
        x_h = F.interpolate(x_h, size=(h, w), mode='bilinear', align_corners=True)

        # Vertical strip pooling
        x_w = self.pool_vertical(x)  # (B, C, 1, pool_w)
        x_w = self.conv_w(x_w)  # (B, inter_c, 1, pool_w)
        x_w = F.interpolate(x_w, size=(h, w), mode='bilinear', align_corners=True)

        # Fuse horizontal and vertical (element-wise sum, then project)
        strip_out = self.conv_fusion(x_h + x_w)

        # Global context
        global_out = self.global_pool(x)
        global_out = F.interpolate(global_out, size=(h, w), mode='bilinear', align_corners=True)

        # Combine strip context with global context and original features
        # strip_out is residual to x, global_out is additional context
        combined = torch.cat([x + strip_out, global_out], dim=1)
        out = self.conv_out(combined)

        return out


class PolarizedSelfAttention(nn.Module):
    """
    Polarized Self-Attention (PSA)

    Efficient self-attention that decomposes attention into:
    1. Channel-only branch: Learns channel weights using spatial softmax
    2. Spatial-only branch: Learns spatial weights using channel softmax

    Much more efficient than standard self-attention while maintaining
    high-quality pixel-wise predictions.

    Args:
        channels: Number of input channels
        reduction: Channel reduction ratio (default: 2)
    """

    def __init__(self, channels: int, reduction: int = 2):
        super().__init__()

        self.channels = channels
        reduced_channels = channels // reduction

        # ========== Channel-only branch ==========
        # Computes channel attention using spatial aggregation

        # Value projection for channel branch
        self.ch_wv = nn.Conv2d(channels, reduced_channels, kernel_size=1)

        # Query projection (reduces to single channel for spatial attention)
        self.ch_wq = nn.Conv2d(channels, 1, kernel_size=1)

        # Output projection for channel branch
        self.ch_wz = nn.Conv2d(reduced_channels, channels, kernel_size=1)

        # Layer normalization for channel branch output
        self.ch_ln = nn.LayerNorm([channels, 1, 1])

        # ========== Spatial-only branch ==========
        # Computes spatial attention using channel aggregation

        # Value projection for spatial branch
        self.sp_wv = nn.Conv2d(channels, reduced_channels, kernel_size=1)

        # Query projection for spatial branch
        self.sp_wq = nn.Conv2d(channels, reduced_channels, kernel_size=1)

        # Output projection for spatial branch
        self.sp_wz = nn.Conv2d(reduced_channels, channels, kernel_size=1)

        # Global average pooling for spatial branch
        self.sp_agp = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Attention-weighted tensor of shape (B, C, H, W)
        """
        b, c, h, w = x.size()
        reduced_c = c // 2

        # ========== Channel Polarized Attention ==========
        # Value: (B, reduced_c, H, W)
        ch_wv = self.ch_wv(x)

        # Query: (B, 1, H, W) -> (B, 1, H*W) -> softmax over spatial
        ch_wq = self.ch_wq(x)
        ch_wq = ch_wq.view(b, 1, -1)
        ch_wq = F.softmax(ch_wq, dim=-1)  # Spatial softmax

        # Value: (B, reduced_c, H*W)
        ch_wv = ch_wv.view(b, reduced_c, -1)

        # Aggregate: (B, reduced_c, H*W) @ (B, H*W, 1) = (B, reduced_c, 1)
        ch_out = torch.bmm(ch_wv, ch_wq.transpose(1, 2))
        ch_out = ch_out.view(b, reduced_c, 1, 1)

        # Project back to original channels
        ch_out = self.ch_wz(ch_out)  # (B, C, 1, 1)
        ch_out = self.ch_ln(ch_out)  # Layer norm
        ch_out = torch.sigmoid(ch_out)

        # ========== Spatial Polarized Attention ==========
        # Value: (B, reduced_c, H, W)
        sp_wv = self.sp_wv(x)

        # Query: (B, reduced_c, H, W) -> global pool -> (B, reduced_c, 1, 1)
        sp_wq = self.sp_wq(x)
        sp_wq = self.sp_agp(sp_wq)
        sp_wq = sp_wq.view(b, reduced_c, 1)
        sp_wq = F.softmax(sp_wq, dim=1)  # Channel softmax

        # Value: (B, reduced_c, H*W)
        sp_wv = sp_wv.view(b, reduced_c, -1)

        # Aggregate: (B, 1, reduced_c) @ (B, reduced_c, H*W) = (B, 1, H*W)
        sp_out = torch.bmm(sp_wq.transpose(1, 2), sp_wv)
        sp_out = sp_out.view(b, 1, h, w)

        # Project back
        sp_out = self.sp_wz(sp_out.expand(-1, reduced_c, -1, -1))  # (B, C, H, W)
        sp_out = torch.sigmoid(sp_out)

        # ========== Combine both branches ==========
        # Multiply channel attention and spatial attention
        return x * ch_out * sp_out


class MultiScaleFusionWithStripPSA(nn.Module):
    """
    Multi-scale feature fusion module combining Strip Pooling and PSA.

    Applies Strip Pooling to each scale, then uses PSA to refine
    the concatenated features.

    Args:
        num_scales: Number of input scales
        channels: Number of channels per scale
        pool_size: Strip pooling size
    """

    def __init__(self, num_scales: int, channels: int,
                 pool_size: Tuple[int, int] = (20, 12)):
        super().__init__()

        self.num_scales = num_scales

        # Strip pooling for each scale
        self.strip_pools = nn.ModuleList([
            StripPooling(channels, pool_size) for _ in range(num_scales)
        ])

        # PSA for fused features
        self.psa = PolarizedSelfAttention(channels * num_scales)

        # Final projection
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * num_scales, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            features: List of feature tensors from different scales
                     All should have same spatial size

        Returns:
            Fused feature tensor
        """
        # Apply strip pooling to each scale
        enhanced = []
        for feat, strip_pool in zip(features, self.strip_pools):
            enhanced.append(strip_pool(feat))

        # Concatenate all scales
        concat = torch.cat(enhanced, dim=1)

        # PSA attention
        attended = self.psa(concat)

        # Final fusion
        return self.fusion_conv(attended)


class StripPSADecoder(nn.Module):
    """
    Decoder block combining Strip Pooling and PSA for segmentation.

    Used as a replacement for standard decoder blocks with enhanced
    long-range dependency modeling.

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        pool_size: Strip pooling size
    """

    def __init__(self, in_channels: int, out_channels: int,
                 pool_size: Tuple[int, int] = (20, 12)):
        super().__init__()

        # Initial convolution
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # Strip pooling for long-range dependencies
        self.strip_pool = StripPooling(out_channels, pool_size)

        # PSA for attention refinement
        self.psa = PolarizedSelfAttention(out_channels)

        # Final convolution
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: Input feature tensor
            skip: Optional skip connection tensor

        Returns:
            Decoded feature tensor
        """
        # Initial processing
        out = self.conv1(x)

        # Strip pooling
        out = self.strip_pool(out)

        # PSA attention
        out = self.psa(out)

        # Skip connection
        if skip is not None:
            out = out + skip

        # Final processing
        out = self.conv2(out)

        return out


if __name__ == "__main__":
    print("Testing Strip Pooling and PSA Modules")
    print("=" * 50)

    # Test StripPooling
    print("\nTesting StripPooling:")
    x = torch.randn(2, 256, 64, 64)
    strip_pool = StripPooling(256, pool_size=(20, 12))
    out = strip_pool(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")
    print(f"  Parameters: {sum(p.numel() for p in strip_pool.parameters()):,}")

    # Test PSA
    print("\nTesting PolarizedSelfAttention:")
    psa = PolarizedSelfAttention(256, reduction=2)
    out = psa(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")
    print(f"  Parameters: {sum(p.numel() for p in psa.parameters()):,}")

    # Test MultiScaleFusionWithStripPSA
    print("\nTesting MultiScaleFusionWithStripPSA:")
    features = [torch.randn(2, 256, 32, 32) for _ in range(3)]
    fusion = MultiScaleFusionWithStripPSA(num_scales=3, channels=256)
    out = fusion(features)
    print(f"  Input: 3 x {features[0].shape} -> Output: {out.shape}")
    print(f"  Parameters: {sum(p.numel() for p in fusion.parameters()):,}")

    # Test StripPSADecoder
    print("\nTesting StripPSADecoder:")
    x = torch.randn(2, 512, 32, 32)
    decoder = StripPSADecoder(512, 256)
    out = decoder(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")
    print(f"  Parameters: {sum(p.numel() for p in decoder.parameters()):,}")
