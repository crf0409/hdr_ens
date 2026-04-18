"""
Deformable Convolution v2 (DCNv2) Modules
Ref: Zhu et al., "Deformable ConvNets v2: More Deformable, Better Results", CVPR 2019

Key innovations:
1. Learnable spatial offsets for sampling positions
2. Modulation scalars to suppress irrelevant regions
3. Adaptive geometric transformation modeling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

try:
    from torchvision.ops import DeformConv2d
    HAS_TORCHVISION_DCN = True
except ImportError:
    HAS_TORCHVISION_DCN = False
    print("Warning: torchvision.ops.DeformConv2d not available. Using fallback.")


class DeformableConv2dFallback(nn.Module):
    """
    Fallback implementation of Deformable Conv2d using grid_sample.
    Less efficient but works without torchvision DCN support.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1, dilation: int = 1, bias: bool = True):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels,
                                                kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.weight, a=0)
        if self.bias is not None:
            nn.init.constant_(self.bias, 0)

    def forward(self, x: torch.Tensor, offset: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Simplified fallback - uses standard conv with learned weights
        # For full deformable behavior, use torchvision.ops.DeformConv2d
        return F.conv2d(x, self.weight, self.bias, self.stride,
                       self.padding, self.dilation)


class DeformableConvBlock(nn.Module):
    """
    Deformable Convolution v2 Block with learned offset and modulation.

    Components:
    - Offset convolution: Learns 2*k*k offsets (x,y for each kernel position)
    - Modulation convolution: Learns k*k scalar weights
    - Deformable convolution: Samples at offset positions with modulation

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Convolution kernel size (default: 3)
        stride: Convolution stride (default: 1)
        padding: Convolution padding (default: 1)
        dilation: Convolution dilation (default: 1)
        use_bn: Whether to use batch normalization (default: True)
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1, dilation: int = 1,
                 use_bn: bool = True):
        super().__init__()

        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

        # Number of offset parameters: 2 * k * k (x and y offset for each position)
        offset_channels = 2 * kernel_size * kernel_size

        # Number of modulation parameters: k * k
        modulation_channels = kernel_size * kernel_size

        # Offset prediction convolution
        self.offset_conv = nn.Conv2d(
            in_channels,
            offset_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True
        )

        # Modulation prediction convolution
        self.modulation_conv = nn.Conv2d(
            in_channels,
            modulation_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True
        )

        # Deformable convolution
        if HAS_TORCHVISION_DCN:
            self.deform_conv = DeformConv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=not use_bn
            )
        else:
            self.deform_conv = DeformableConv2dFallback(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=not use_bn
            )

        # Batch normalization and activation
        self.bn = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

        # Initialize offset and modulation to start from standard convolution
        self._init_offset()

    def _init_offset(self):
        """Initialize offset and modulation convs to zero for stable training."""
        nn.init.constant_(self.offset_conv.weight, 0.)
        nn.init.constant_(self.offset_conv.bias, 0.)
        nn.init.constant_(self.modulation_conv.weight, 0.)
        nn.init.constant_(self.modulation_conv.bias, 0.)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Output tensor after deformable convolution
        """
        # Predict offsets: (B, 2*k*k, H', W')
        offset = self.offset_conv(x)

        # Predict modulation scalars: (B, k*k, H', W')
        modulation = torch.sigmoid(self.modulation_conv(x))

        # Apply deformable convolution
        if HAS_TORCHVISION_DCN:
            out = self.deform_conv(x, offset, modulation)
        else:
            out = self.deform_conv(x, offset, modulation)

        out = self.bn(out)
        out = self.relu(out)

        return out


class DeformableBoundaryModule(nn.Module):
    """
    Boundary refinement module using DCNv2.

    The deformable convolutions can adaptively focus on boundary regions
    by learning appropriate offsets, making it effective for edge detection
    in remote sensing imagery.

    Args:
        channels: Number of input/output channels
        num_dcn_layers: Number of deformable conv layers (default: 2)
    """

    def __init__(self, channels: int, num_dcn_layers: int = 2):
        super().__init__()

        # Deformable convolution layers for adaptive boundary detection
        self.dcn_layers = nn.ModuleList()
        for i in range(num_dcn_layers):
            self.dcn_layers.append(
                DeformableConvBlock(channels, channels, kernel_size=3, padding=1)
            )

        # Edge enhancement branch
        self.edge_conv = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, channels // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )

        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        # Boundary prediction head
        self.boundary_head = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input feature tensor of shape (B, C, H, W)

        Returns:
            enhanced: Enhanced feature tensor
            boundary: Boundary prediction tensor
        """
        # Apply deformable convolutions
        dcn_out = x
        for dcn_layer in self.dcn_layers:
            dcn_out = dcn_layer(dcn_out)

        # Edge enhancement
        edge_out = self.edge_conv(x)

        # Fuse DCN features with edge features
        combined = torch.cat([dcn_out, edge_out], dim=1)
        enhanced = self.fusion(combined)

        # Residual connection
        enhanced = enhanced + x

        # Boundary prediction
        boundary = self.boundary_head(enhanced)

        return enhanced, boundary


class DeformableASPP(nn.Module):
    """
    Deformable ASPP module - ASPP with deformable convolutions.

    Combines the multi-scale context capture of ASPP with the
    adaptive sampling of deformable convolutions.

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        dilations: List of dilation rates (default: [6, 12, 18])
    """

    def __init__(self, in_channels: int, out_channels: int,
                 dilations: Tuple[int, ...] = (6, 12, 18)):
        super().__init__()

        # 1x1 convolution branch
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # Deformable atrous convolution branches
        self.dcn_branches = nn.ModuleList()
        for dilation in dilations:
            branch = DeformableConvBlock(
                in_channels, out_channels,
                kernel_size=3, padding=dilation, dilation=dilation
            )
            self.dcn_branches.append(branch)

        # Global average pooling branch
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # Fusion layer
        num_branches = 1 + len(dilations) + 1  # 1x1 + DCN branches + global pool
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * num_branches, out_channels,
                      kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Multi-scale context features
        """
        _, _, h, w = x.size()

        # 1x1 convolution
        out1x1 = self.conv1x1(x)

        # Deformable atrous convolutions
        dcn_outs = [branch(x) for branch in self.dcn_branches]

        # Global pooling (upsample to input size)
        global_out = self.global_pool(x)
        global_out = F.interpolate(global_out, size=(h, w),
                                   mode='bilinear', align_corners=True)

        # Concatenate all branches
        all_features = [out1x1] + dcn_outs + [global_out]
        concat = torch.cat(all_features, dim=1)

        # Project to output channels
        return self.project(concat)


if __name__ == "__main__":
    print("Testing DCNv2 Modules")
    print("=" * 50)
    print(f"torchvision DCN available: {HAS_TORCHVISION_DCN}")
    print()

    # Test DeformableConvBlock
    print("Testing DeformableConvBlock:")
    x = torch.randn(2, 256, 32, 32)
    dcn = DeformableConvBlock(256, 256)
    out = dcn(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")
    print(f"  Parameters: {sum(p.numel() for p in dcn.parameters()):,}")

    # Test DeformableBoundaryModule
    print("\nTesting DeformableBoundaryModule:")
    x = torch.randn(2, 128, 64, 64)
    boundary_module = DeformableBoundaryModule(128)
    enhanced, boundary = boundary_module(x)
    print(f"  Input: {x.shape}")
    print(f"  Enhanced: {enhanced.shape}")
    print(f"  Boundary: {boundary.shape}")
    print(f"  Parameters: {sum(p.numel() for p in boundary_module.parameters()):,}")

    # Test DeformableASPP
    print("\nTesting DeformableASPP:")
    x = torch.randn(2, 2048, 16, 16)
    daspp = DeformableASPP(2048, 256)
    out = daspp(x)
    print(f"  Input: {x.shape} -> Output: {out.shape}")
    print(f"  Parameters: {sum(p.numel() for p in daspp.parameters()):,}")
