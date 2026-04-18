"""
Global Context Modules for Semantic Segmentation

Includes:
- GCNet (Global Context Network): Simplified Non-local with O(N) complexity
- OCR (Object-Contextual Representations): Object context aggregation

References:
- GCNet: Cao et al., "GCNet: Non-local Networks Meet Squeeze-Excitation Networks and Beyond", ICCVW 2019
- OCR: Yuan et al., "Object-Contextual Representations for Semantic Segmentation", ECCV 2020
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class GlobalContextBlock(nn.Module):
    """
    Global Context Block (GCNet)

    Key insight: In Non-local networks, the attention maps for different query
    positions are almost the same. So we can simplify by sharing the global
    context for all positions.

    Structure:
    1. Context Modeling: 1x1 conv + softmax to get global attention weights
    2. Transform: Bottleneck to process global context
    3. Fusion: Add transformed context to input (residual)

    Complexity: O(N) instead of O(N^2) for Non-local

    Args:
        channels: Number of input/output channels
        reduction: Channel reduction ratio for bottleneck (default: 16)
        fusion_type: How to fuse context ('add' or 'mul', default: 'add')
    """

    def __init__(self, channels: int, reduction: int = 16, fusion_type: str = 'add'):
        super().__init__()

        self.channels = channels
        self.fusion_type = fusion_type

        # Context modeling: compute global attention weights
        # (B, C, H, W) -> (B, 1, H, W) -> softmax over spatial -> (B, 1, H*W)
        self.context_conv = nn.Conv2d(channels, 1, kernel_size=1)

        # Transform: bottleneck to reduce computation
        # Global context (B, C, 1, 1) -> (B, C//r, 1, 1) -> (B, C, 1, 1)
        self.transform = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.LayerNorm([channels // reduction, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1)
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.context_conv.weight, mode='fan_in', nonlinearity='relu')
        if self.context_conv.bias is not None:
            nn.init.constant_(self.context_conv.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Context-enhanced tensor of shape (B, C, H, W)
        """
        b, c, h, w = x.size()

        # Context Modeling: compute global attention weights
        # context_weights: (B, 1, H, W) -> (B, 1, H*W) -> softmax -> (B, 1, H*W)
        context_weights = self.context_conv(x)
        context_weights = context_weights.view(b, 1, -1)  # (B, 1, H*W)
        context_weights = F.softmax(context_weights, dim=-1)  # attention over spatial

        # Aggregate global context
        # x_flat: (B, C, H*W), context_weights: (B, 1, H*W) -> (B, H*W, 1)
        # global_context: (B, C, H*W) @ (B, H*W, 1) = (B, C, 1) -> (B, C, 1, 1)
        x_flat = x.view(b, c, -1)
        global_context = torch.bmm(x_flat, context_weights.transpose(1, 2))
        global_context = global_context.view(b, c, 1, 1)

        # Transform
        transformed = self.transform(global_context)

        # Fusion: add or multiply
        if self.fusion_type == 'add':
            return x + transformed
        else:
            return x * torch.sigmoid(transformed)


class GlobalContextModule(nn.Module):
    """
    Extended Global Context Module with multi-branch structure.

    Combines:
    - Global context block
    - Local context (3x3 conv)
    - Channel attention refinement

    Args:
        channels: Number of input/output channels
        reduction: Channel reduction ratio
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()

        # Global context branch
        self.gc_block = GlobalContextBlock(channels, reduction)

        # Local context branch
        self.local_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        # Channel attention for fusion
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels * 2, kernel_size=1),
            nn.Sigmoid()
        )

        # Final fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Global context
        global_ctx = self.gc_block(x)

        # Local context
        local_ctx = self.local_conv(x)

        # Concatenate
        combined = torch.cat([global_ctx, local_ctx], dim=1)

        # Channel attention
        attn = self.channel_attention(combined)
        combined = combined * attn

        # Fusion
        out = self.fusion(combined)

        return out + x  # Residual


class SpatialOCRModule(nn.Module):
    """
    Spatial OCR Module (simplified version)

    Uses soft object regions from segmentation predictions to aggregate
    object-contextual representations.

    Args:
        in_channels: Number of input feature channels
        key_channels: Number of key/query channels
        out_channels: Number of output channels
        num_classes: Number of segmentation classes
    """

    def __init__(self, in_channels: int, key_channels: int,
                 out_channels: int, num_classes: int):
        super().__init__()

        self.num_classes = num_classes

        # Pixel representation transform
        self.f_pixel = nn.Sequential(
            nn.Conv2d(in_channels, key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(key_channels),
            nn.ReLU(inplace=True)
        )

        # Object region representation transform
        self.f_object = nn.Sequential(
            nn.Conv2d(in_channels, key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(key_channels),
            nn.ReLU(inplace=True)
        )

        # Object context transform
        self.f_down = nn.Sequential(
            nn.Conv2d(in_channels, key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(key_channels),
            nn.ReLU(inplace=True)
        )

        # Context aggregation transform
        self.f_up = nn.Sequential(
            nn.Conv2d(key_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        # Final output projection
        self.conv_out = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor, soft_regions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Feature tensor of shape (B, C, H, W)
            soft_regions: Soft segmentation mask of shape (B, num_classes, H, W)

        Returns:
            Object-context enhanced features of shape (B, out_channels, H, W)
        """
        b, c, h, w = x.size()

        # Pixel representations
        pixel_rep = self.f_pixel(x)  # (B, key_c, H, W)

        # Object representations
        object_rep = self.f_object(x)  # (B, key_c, H, W)

        # Flatten spatial dimensions
        soft_regions_flat = soft_regions.view(b, self.num_classes, -1)  # (B, K, H*W)
        soft_regions_flat = F.softmax(soft_regions_flat, dim=-1)

        object_rep_flat = object_rep.view(b, -1, h * w)  # (B, key_c, H*W)

        # Aggregate object context
        # (B, K, H*W) @ (B, H*W, key_c) = (B, K, key_c)
        object_context = torch.bmm(soft_regions_flat, object_rep_flat.transpose(1, 2))

        # Compute pixel-object similarity
        pixel_rep_flat = pixel_rep.view(b, -1, h * w).transpose(1, 2)  # (B, H*W, key_c)

        # (B, H*W, key_c) @ (B, key_c, K) = (B, H*W, K)
        similarity = torch.bmm(pixel_rep_flat, object_context.transpose(1, 2))
        similarity = F.softmax(similarity, dim=-1)

        # Aggregate object context to pixels
        # (B, H*W, K) @ (B, K, key_c) = (B, H*W, key_c)
        pixel_object_context = torch.bmm(similarity, object_context)
        pixel_object_context = pixel_object_context.transpose(1, 2).view(b, -1, h, w)

        # Transform and fuse
        context_up = self.f_up(pixel_object_context)
        out = self.conv_out(torch.cat([x, context_up], dim=1))

        return out


class SimplifiedOCR(nn.Module):
    """
    Simplified OCR without explicit object regions.

    Uses self-attention style aggregation with learned class queries.

    Args:
        channels: Number of input/output channels
        num_classes: Number of segmentation classes
        reduction: Channel reduction ratio
    """

    def __init__(self, channels: int, num_classes: int, reduction: int = 4):
        super().__init__()

        self.num_classes = num_classes
        key_channels = channels // reduction

        # Learn class prototypes (queries)
        self.class_queries = nn.Parameter(torch.randn(1, num_classes, key_channels))

        # Key and value projections
        self.key_conv = nn.Conv2d(channels, key_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(channels, key_channels, kernel_size=1)

        # Output projection
        self.out_conv = nn.Sequential(
            nn.Conv2d(key_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Feature tensor of shape (B, C, H, W)

        Returns:
            Enhanced feature tensor
        """
        b, c, h, w = x.size()

        # Key and value projections
        key = self.key_conv(x).view(b, -1, h * w)  # (B, key_c, H*W)
        value = self.value_conv(x).view(b, -1, h * w)  # (B, key_c, H*W)

        # Expand class queries for batch
        queries = self.class_queries.expand(b, -1, -1)  # (B, K, key_c)

        # Compute attention: queries @ keys
        # (B, K, key_c) @ (B, key_c, H*W) = (B, K, H*W)
        attn = torch.bmm(queries, key)
        attn = F.softmax(attn / (key.size(1) ** 0.5), dim=-1)

        # Aggregate values by class
        # (B, K, H*W) @ (B, H*W, key_c) = (B, K, key_c)
        class_context = torch.bmm(attn, value.transpose(1, 2))

        # Distribute back to pixels
        # (B, H*W, K) @ (B, K, key_c) = (B, H*W, key_c)
        attn_t = attn.transpose(1, 2)  # (B, H*W, K)
        pixel_context = torch.bmm(attn_t, class_context)  # (B, H*W, key_c)
        pixel_context = pixel_context.transpose(1, 2).view(b, -1, h, w)

        # Output projection with residual
        out = self.out_conv(pixel_context)
        return x + out


if __name__ == "__main__":
    print("Testing Global Context Modules")
    print("=" * 50)

    # Test GlobalContextBlock
    print("\nTesting GlobalContextBlock:")
    x = torch.randn(2, 256, 32, 32)
    gc_block = GlobalContextBlock(256, reduction=16)
    out = gc_block(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")
    print(f"  Parameters: {sum(p.numel() for p in gc_block.parameters()):,}")

    # Test GlobalContextModule
    print("\nTesting GlobalContextModule:")
    gc_module = GlobalContextModule(256, reduction=16)
    out = gc_module(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")
    print(f"  Parameters: {sum(p.numel() for p in gc_module.parameters()):,}")

    # Test SpatialOCRModule
    print("\nTesting SpatialOCRModule:")
    x = torch.randn(2, 512, 32, 32)
    soft_regions = torch.randn(2, 5, 32, 32)  # 5 classes
    ocr = SpatialOCRModule(512, 256, 512, 5)
    out = ocr(x, soft_regions)
    print(f"  Input: {x.shape}, Regions: {soft_regions.shape}")
    print(f"  Output: {out.shape}")
    print(f"  Parameters: {sum(p.numel() for p in ocr.parameters()):,}")

    # Test SimplifiedOCR
    print("\nTesting SimplifiedOCR:")
    x = torch.randn(2, 256, 32, 32)
    simplified_ocr = SimplifiedOCR(256, num_classes=5, reduction=4)
    out = simplified_ocr(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")
    print(f"  Parameters: {sum(p.numel() for p in simplified_ocr.parameters()):,}")
