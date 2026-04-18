"""
Attention modules for feature enhancement
- Squeeze-and-Excitation (SE) Block
- Convolutional Block Attention Module (CBAM)
- Self-Attention
- ECA (Efficient Channel Attention)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block for channel attention.
    Ref: Hu et al., "Squeeze-and-Excitation Networks", CVPR 2018

    Adaptively recalibrates channel-wise feature responses by
    explicitly modeling interdependencies between channels.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        # Squeeze: Global average pooling
        y = self.squeeze(x).view(b, c)
        # Excitation: FC layers with sigmoid
        y = self.excitation(y).view(b, c, 1, 1)
        # Scale: Multiply input by attention weights
        return x * y.expand_as(x)


class ChannelAttention(nn.Module):
    """Channel attention module for CBAM"""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()

        # Average pooling path
        avg_out = self.fc(self.avg_pool(x).view(b, c))

        # Max pooling path
        max_out = self.fc(self.max_pool(x).view(b, c))

        # Combine and apply sigmoid
        out = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * out.expand_as(x)


class SpatialAttention(nn.Module):
    """Spatial attention module for CBAM"""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel-wise statistics
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        # Concatenate and convolve
        combined = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(combined))

        return x * attention


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module
    Ref: Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018

    Sequentially applies channel and spatial attention.
    """

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class SelfAttention(nn.Module):
    """
    Self-Attention module for capturing long-range dependencies.
    Ref: Wang et al., "Non-local Neural Networks", CVPR 2018
    """

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.channels = channels
        self.reduced_channels = channels // reduction

        self.query = nn.Conv2d(channels, self.reduced_channels, kernel_size=1)
        self.key = nn.Conv2d(channels, self.reduced_channels, kernel_size=1)
        self.value = nn.Conv2d(channels, self.reduced_channels, kernel_size=1)
        self.out = nn.Conv2d(self.reduced_channels, channels, kernel_size=1)

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()

        # Project to lower dimension
        query = self.query(x).view(b, -1, h * w).permute(0, 2, 1)  # (B, HW, C')
        key = self.key(x).view(b, -1, h * w)  # (B, C', HW)
        value = self.value(x).view(b, -1, h * w)  # (B, C', HW)

        # Attention scores
        attention = torch.bmm(query, key)  # (B, HW, HW)
        attention = F.softmax(attention, dim=-1)

        # Apply attention to values
        out = torch.bmm(value, attention.permute(0, 2, 1))  # (B, C', HW)
        out = out.view(b, -1, h, w)
        out = self.out(out)

        # Residual connection with learnable weight
        return self.gamma * out + x


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention for feature refinement.
    More computationally efficient than full self-attention.
    """

    def __init__(self, channels: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        assert channels % num_heads == 0

        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()

        # Compute Q, K, V
        qkv = self.qkv(x).reshape(b, 3, self.num_heads, self.head_dim, h * w)
        qkv = qkv.permute(1, 0, 2, 4, 3)  # (3, B, heads, HW, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        # Apply attention
        out = (attn @ v).transpose(2, 3).reshape(b, c, h, w)
        out = self.proj(out)

        return out + x  # Residual connection


class ECABlock(nn.Module):
    """
    Efficient Channel Attention Block
    Ref: Wang et al., "ECA-Net: Efficient Channel Attention", CVPR 2020

    Uses 1D convolution instead of FC layers for more efficient
    channel attention with adaptive kernel size.
    """

    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()

        # Adaptive kernel size based on channel dimension
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1
        k = max(3, k)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        y = self.avg_pool(x).view(b, 1, c)
        y = self.conv(y)
        y = self.sigmoid(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ScaleAttention(nn.Module):
    """
    Scale-wise attention for multi-scale feature fusion.
    Learns to weight features from different scales adaptively.
    """

    def __init__(self, num_scales: int, channels: int):
        super().__init__()
        self.num_scales = num_scales

        # Global context extraction
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Scale attention network
        self.fc = nn.Sequential(
            nn.Linear(channels * num_scales, channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels, num_scales, bias=False),
            nn.Softmax(dim=1)
        )

    def forward(self, features: list) -> torch.Tensor:
        """
        Args:
            features: List of tensors from different scales, all with same spatial size

        Returns:
            Weighted combination of features
        """
        b, c, h, w = features[0].size()

        # Global context from each scale
        contexts = []
        for f in features:
            ctx = self.global_pool(f).view(b, c)
            contexts.append(ctx)

        # Concatenate contexts
        combined = torch.cat(contexts, dim=1)  # (B, C*num_scales)

        # Compute scale weights
        weights = self.fc(combined)  # (B, num_scales)
        weights = weights.view(b, self.num_scales, 1, 1, 1)

        # Stack features and apply weights
        stacked = torch.stack(features, dim=1)  # (B, num_scales, C, H, W)
        weighted = (stacked * weights).sum(dim=1)  # (B, C, H, W)

        return weighted


def get_attention_module(attention_type: str, channels: int, **kwargs) -> nn.Module:
    """
    Factory function to get attention module.

    Args:
        attention_type: Type of attention ('se', 'cbam', 'self', 'multihead', 'eca')
        channels: Number of input channels
        **kwargs: Additional arguments for specific attention modules

    Returns:
        Attention module
    """
    if attention_type == "se":
        return SEBlock(channels, reduction=kwargs.get('reduction', 16))
    elif attention_type == "cbam":
        return CBAM(channels, reduction=kwargs.get('reduction', 16))
    elif attention_type == "self":
        return SelfAttention(channels, reduction=kwargs.get('reduction', 8))
    elif attention_type == "multihead":
        return MultiHeadSelfAttention(
            channels,
            num_heads=kwargs.get('num_heads', 8),
            dropout=kwargs.get('dropout', 0.1)
        )
    elif attention_type == "eca":
        return ECABlock(channels, gamma=kwargs.get('gamma', 2), b=kwargs.get('b', 1))
    else:
        raise ValueError(f"Unknown attention type: {attention_type}")


if __name__ == "__main__":
    # Test attention modules
    x = torch.randn(2, 256, 32, 32)

    print("Testing attention modules:")

    se = SEBlock(256)
    out = se(x)
    print(f"  SE Block: {x.shape} -> {out.shape}")

    cbam = CBAM(256)
    out = cbam(x)
    print(f"  CBAM: {x.shape} -> {out.shape}")

    self_attn = SelfAttention(256)
    out = self_attn(x)
    print(f"  Self-Attention: {x.shape} -> {out.shape}")

    # Test scale attention
    features = [torch.randn(2, 256, 32, 32) for _ in range(3)]
    scale_attn = ScaleAttention(3, 256)
    out = scale_attn(features)
    print(f"  Scale Attention (3 scales): {features[0].shape} -> {out.shape}")
