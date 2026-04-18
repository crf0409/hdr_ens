"""
MultiScaleFusionNet Variants with Advanced Improvement Modules

Four innovative improvements on the base MultiScaleFusionNet:
1. ECA (Efficient Channel Attention) - More efficient channel attention
2. DCNv2 (Deformable Convolution v2) - Adaptive spatial sampling
3. GCNet (Global Context Network) - Simplified global context
4. Strip Pooling + PSA - Long-range dependencies + polarized attention

Each variant maintains the core multi-scale fusion architecture while
introducing specific improvements for different aspects of feature learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional

from .backbones import get_backbone
from .attention import ScaleAttention, get_attention_module
from .deeplabv3plus import ASPP
from .eca_attention import ECABlock
from .dcn_modules import DeformableConvBlock, DeformableBoundaryModule
from .context_modules import GlobalContextBlock, GlobalContextModule
from .strip_psa_modules import StripPooling, PolarizedSelfAttention, MultiScaleFusionWithStripPSA


class MultiScaleEncoder(nn.Module):
    """Encoder that processes input at multiple scales simultaneously."""

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        in_channels: int = 4,
        scales: List[float] = [0.5, 1.0, 2.0]
    ):
        super().__init__()
        self.scales = scales
        self.num_scales = len(scales)

        self.backbone = get_backbone(backbone, pretrained, in_channels)
        self.encoder_channels = self.backbone.channels

        self.scale_adapters = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.encoder_channels[-1], 256, kernel_size=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True)
            ) for _ in scales
        ])

    def forward(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        b, c, h, w = x.shape
        all_features = {f'scale_{i}': [] for i in range(self.num_scales)}
        deep_features = []

        for i, scale in enumerate(self.scales):
            if scale != 1.0:
                scaled_h = int(h * scale)
                scaled_w = int(w * scale)
                scaled_x = F.interpolate(x, size=(scaled_h, scaled_w), mode='bilinear', align_corners=True)
            else:
                scaled_x = x

            features = self.backbone(scaled_x)
            all_features[f'scale_{i}'] = features

            adapted = self.scale_adapters[i](features[-1])
            if scale != 1.0:
                target_h = h // 32
                target_w = w // 32
                adapted = F.interpolate(adapted, size=(target_h, target_w), mode='bilinear', align_corners=True)
            deep_features.append(adapted)

        return {
            'features': all_features,
            'deep_features': deep_features
        }


class AdaptiveFeatureFusion(nn.Module):
    """Adaptively fuses features from multiple scales."""

    def __init__(self, num_scales: int, channels: int, fusion_type: str = "attention"):
        super().__init__()
        self.num_scales = num_scales
        self.fusion_type = fusion_type

        if fusion_type == "attention":
            self.scale_attention = ScaleAttention(num_scales, channels)
        elif fusion_type == "concat":
            self.fusion_conv = nn.Sequential(
                nn.Conv2d(channels * num_scales, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True)
            )
        elif fusion_type == "weighted":
            self.weights = nn.Parameter(torch.ones(num_scales) / num_scales)

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        if self.fusion_type == "attention":
            return self.scale_attention(features)
        elif self.fusion_type == "concat":
            return self.fusion_conv(torch.cat(features, dim=1))
        elif self.fusion_type == "weighted":
            weights = F.softmax(self.weights, dim=0)
            return sum(w * f for w, f in zip(weights, features))


class FeaturePyramidDecoderECA(nn.Module):
    """Feature Pyramid Decoder with ECA attention."""

    def __init__(
        self,
        encoder_channels: List[int],
        decoder_channels: int = 256
    ):
        super().__init__()

        self.laterals = nn.ModuleList([
            nn.Conv2d(ch, decoder_channels, kernel_size=1, bias=False)
            for ch in encoder_channels
        ])

        self.smooths = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(decoder_channels),
                nn.ReLU(inplace=True)
            ) for _ in encoder_channels
        ])

        # ECA attention at each level
        self.eca_modules = nn.ModuleList([
            ECABlock(decoder_channels) for _ in encoder_channels
        ])

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        pyramid = []
        prev = None

        for i in range(len(features) - 1, -1, -1):
            lateral = self.laterals[i](features[i])

            if prev is not None:
                prev_up = F.interpolate(prev, size=lateral.shape[2:], mode='bilinear', align_corners=True)
                lateral = lateral + prev_up

            smoothed = self.smooths[i](lateral)
            smoothed = self.eca_modules[i](smoothed)

            pyramid.insert(0, smoothed)
            prev = smoothed

        return pyramid


class BoundaryRefinementModuleECA(nn.Module):
    """Boundary refinement with ECA attention."""

    def __init__(self, channels: int):
        super().__init__()

        self.edge_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)

        self.enhance = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        self.boundary_attention = ECABlock(channels)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        edges = self.edge_conv(x)
        combined = torch.cat([x, edges], dim=1)
        enhanced = self.enhance(combined)
        boundary_features = self.boundary_attention(enhanced)
        output = x + boundary_features
        return output, enhanced


# =============================================================================
# Variant 1: MultiScaleFusionNet with ECA (Efficient Channel Attention)
# =============================================================================

class MultiScaleFusionNetECA(nn.Module):
    """
    MultiScaleFusionNet with ECA (Efficient Channel Attention)

    Innovation: Replaces SE blocks with ECA blocks for more efficient
    channel attention using 1D convolution with adaptive kernel size.

    Benefits:
    - Fewer parameters than SE
    - Better local cross-channel interaction
    - Adaptive kernel size based on channel dimension
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        backbone: str = "resnet50",
        pretrained: bool = True,
        input_scales: List[float] = [0.5, 1.0, 2.0],
        use_multiscale_input: bool = True,
        use_feature_pyramid: bool = True,
        use_boundary_refinement: bool = True,
        dropout: float = 0.3
    ):
        super().__init__()

        self.use_multiscale_input = use_multiscale_input
        self.use_feature_pyramid = use_feature_pyramid
        self.use_boundary_refinement = use_boundary_refinement
        self.input_scales = input_scales
        self.num_classes = num_classes

        # Encoder
        if use_multiscale_input:
            self.encoder = MultiScaleEncoder(backbone, pretrained, in_channels, input_scales)
            encoder_channels = self.encoder.encoder_channels
        else:
            self.encoder = get_backbone(backbone, pretrained, in_channels)
            encoder_channels = self.encoder.channels

        # Multi-scale fusion with ECA
        if use_multiscale_input:
            self.deep_fusion = AdaptiveFeatureFusion(
                num_scales=len(input_scales),
                channels=256,
                fusion_type="attention"
            )

        # ASPP
        aspp_in_channels = 256 if use_multiscale_input else encoder_channels[-1]
        self.aspp = ASPP(aspp_in_channels, 256, dilations=[6, 12, 18])

        # ECA after ASPP
        self.aspp_eca = ECABlock(256)

        # Feature Pyramid with ECA
        if use_feature_pyramid:
            self.fpn = FeaturePyramidDecoderECA(
                encoder_channels[1:],
                decoder_channels=256
            )
            self.level_fusion = nn.Sequential(
                nn.Conv2d(256 * 5, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        # Boundary refinement with ECA
        if use_boundary_refinement:
            self.boundary_module = BoundaryRefinementModuleECA(128)
            self.boundary_classifier = nn.Conv2d(128, 1, kernel_size=1)

        # Final ECA attention
        self.final_attention = ECABlock(128)

        # Classifier
        self.classifier = nn.Conv2d(128, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        input_size = x.shape[2:]
        outputs = {}

        if self.use_multiscale_input:
            encoded = self.encoder(x)
            deep_features = self.deep_fusion(encoded['deep_features'])
            base_features = encoded['features']['scale_1']
        else:
            base_features = self.encoder(x)
            deep_features = base_features[-1]

        aspp_out = self.aspp(deep_features)
        aspp_out = self.aspp_eca(aspp_out)  # ECA enhancement

        if self.use_feature_pyramid:
            pyramid = self.fpn(base_features[1:])
            target_size = base_features[1].shape[2:]
            pyramid_upsampled = []
            for p in pyramid:
                if p.shape[2:] != target_size:
                    p = F.interpolate(p, size=target_size, mode='bilinear', align_corners=True)
                pyramid_upsampled.append(p)

            aspp_up = F.interpolate(aspp_out, size=target_size, mode='bilinear', align_corners=True)
            pyramid_upsampled.append(aspp_up)

            fused = torch.cat(pyramid_upsampled, dim=1)
            fused = self.level_fusion(fused)
        else:
            fused = F.interpolate(aspp_out, scale_factor=4, mode='bilinear', align_corners=True)

        decoded = self.decoder(fused)

        if self.use_boundary_refinement:
            decoded, boundary_features = self.boundary_module(decoded)
            boundary_pred = self.boundary_classifier(boundary_features)
            boundary_pred = F.interpolate(boundary_pred, size=input_size, mode='bilinear', align_corners=True)
            outputs['boundary'] = boundary_pred

        decoded = self.final_attention(decoded)

        out = self.classifier(decoded)
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)
        outputs['segmentation'] = out

        return outputs


# =============================================================================
# Variant 2: MultiScaleFusionNet with DCNv2 (Deformable Convolution v2)
# =============================================================================

class MultiScaleFusionNetDCN(nn.Module):
    """
    MultiScaleFusionNet with DCNv2 (Deformable Convolution v2)

    Innovation: Uses deformable convolutions for adaptive spatial sampling,
    particularly in boundary detection.

    Benefits:
    - Adaptive to irregular object shapes
    - Better boundary detection for buildings and roads
    - Learned spatial transformations
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        backbone: str = "resnet50",
        pretrained: bool = True,
        input_scales: List[float] = [0.5, 1.0, 2.0],
        use_multiscale_input: bool = True,
        use_feature_pyramid: bool = True,
        use_boundary_refinement: bool = True,
        dropout: float = 0.3
    ):
        super().__init__()

        self.use_multiscale_input = use_multiscale_input
        self.use_feature_pyramid = use_feature_pyramid
        self.use_boundary_refinement = use_boundary_refinement
        self.input_scales = input_scales
        self.num_classes = num_classes

        # Encoder
        if use_multiscale_input:
            self.encoder = MultiScaleEncoder(backbone, pretrained, in_channels, input_scales)
            encoder_channels = self.encoder.encoder_channels
        else:
            self.encoder = get_backbone(backbone, pretrained, in_channels)
            encoder_channels = self.encoder.channels

        if use_multiscale_input:
            self.deep_fusion = AdaptiveFeatureFusion(
                num_scales=len(input_scales),
                channels=256,
                fusion_type="attention"
            )

        # ASPP
        aspp_in_channels = 256 if use_multiscale_input else encoder_channels[-1]
        self.aspp = ASPP(aspp_in_channels, 256, dilations=[6, 12, 18])

        # Feature Pyramid with DCN in smooth layers
        if use_feature_pyramid:
            self.laterals = nn.ModuleList([
                nn.Conv2d(ch, 256, kernel_size=1, bias=False)
                for ch in encoder_channels[1:]
            ])

            # DCN smooth layers
            self.smooths = nn.ModuleList([
                DeformableConvBlock(256, 256) for _ in encoder_channels[1:]
            ])

            self.level_fusion = nn.Sequential(
                nn.Conv2d(256 * 5, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            )

        # Decoder with DCN
        self.decoder = nn.Sequential(
            DeformableConvBlock(256, 256),
            nn.Dropout(dropout),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        # DCN Boundary refinement
        if use_boundary_refinement:
            self.boundary_module = DeformableBoundaryModule(128)
            self.boundary_classifier = nn.Conv2d(128, 1, kernel_size=1)

        # Final attention
        self.final_attention = get_attention_module("se", 128)

        # Classifier
        self.classifier = nn.Conv2d(128, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _fpn_forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """FPN with DCN smooth layers."""
        pyramid = []
        prev = None

        for i in range(len(features) - 1, -1, -1):
            lateral = self.laterals[i](features[i])

            if prev is not None:
                prev_up = F.interpolate(prev, size=lateral.shape[2:], mode='bilinear', align_corners=True)
                lateral = lateral + prev_up

            smoothed = self.smooths[i](lateral)
            pyramid.insert(0, smoothed)
            prev = smoothed

        return pyramid

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        input_size = x.shape[2:]
        outputs = {}

        if self.use_multiscale_input:
            encoded = self.encoder(x)
            deep_features = self.deep_fusion(encoded['deep_features'])
            base_features = encoded['features']['scale_1']
        else:
            base_features = self.encoder(x)
            deep_features = base_features[-1]

        aspp_out = self.aspp(deep_features)

        if self.use_feature_pyramid:
            pyramid = self._fpn_forward(base_features[1:])
            target_size = base_features[1].shape[2:]
            pyramid_upsampled = []
            for p in pyramid:
                if p.shape[2:] != target_size:
                    p = F.interpolate(p, size=target_size, mode='bilinear', align_corners=True)
                pyramid_upsampled.append(p)

            aspp_up = F.interpolate(aspp_out, size=target_size, mode='bilinear', align_corners=True)
            pyramid_upsampled.append(aspp_up)

            fused = torch.cat(pyramid_upsampled, dim=1)
            fused = self.level_fusion(fused)
        else:
            fused = F.interpolate(aspp_out, scale_factor=4, mode='bilinear', align_corners=True)

        decoded = self.decoder(fused)

        if self.use_boundary_refinement:
            decoded, boundary_pred = self.boundary_module(decoded)
            boundary_pred = F.interpolate(boundary_pred, size=input_size, mode='bilinear', align_corners=True)
            outputs['boundary'] = boundary_pred

        decoded = self.final_attention(decoded)

        out = self.classifier(decoded)
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)
        outputs['segmentation'] = out

        return outputs


# =============================================================================
# Variant 3: MultiScaleFusionNet with GCNet (Global Context)
# =============================================================================

class MultiScaleFusionNetGC(nn.Module):
    """
    MultiScaleFusionNet with GCNet (Global Context Network)

    Innovation: Adds global context blocks after ASPP for enhanced
    long-range dependency modeling with O(N) complexity.

    Benefits:
    - Simplified Non-local with shared global context
    - O(N) complexity vs O(N^2) for standard Non-local
    - Better semantic understanding of large scenes
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        backbone: str = "resnet50",
        pretrained: bool = True,
        input_scales: List[float] = [0.5, 1.0, 2.0],
        use_multiscale_input: bool = True,
        use_feature_pyramid: bool = True,
        use_boundary_refinement: bool = True,
        dropout: float = 0.3
    ):
        super().__init__()

        self.use_multiscale_input = use_multiscale_input
        self.use_feature_pyramid = use_feature_pyramid
        self.use_boundary_refinement = use_boundary_refinement
        self.input_scales = input_scales
        self.num_classes = num_classes

        # Encoder
        if use_multiscale_input:
            self.encoder = MultiScaleEncoder(backbone, pretrained, in_channels, input_scales)
            encoder_channels = self.encoder.encoder_channels
        else:
            self.encoder = get_backbone(backbone, pretrained, in_channels)
            encoder_channels = self.encoder.channels

        if use_multiscale_input:
            self.deep_fusion = AdaptiveFeatureFusion(
                num_scales=len(input_scales),
                channels=256,
                fusion_type="attention"
            )

        # ASPP
        aspp_in_channels = 256 if use_multiscale_input else encoder_channels[-1]
        self.aspp = ASPP(aspp_in_channels, 256, dilations=[6, 12, 18])

        # Global Context after ASPP
        self.global_context = GlobalContextModule(256, reduction=16)

        # Feature Pyramid with GC blocks
        if use_feature_pyramid:
            self.laterals = nn.ModuleList([
                nn.Conv2d(ch, 256, kernel_size=1, bias=False)
                for ch in encoder_channels[1:]
            ])

            self.smooths = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True)
                ) for _ in encoder_channels[1:]
            ])

            # GC block at each pyramid level
            self.gc_modules = nn.ModuleList([
                GlobalContextBlock(256, reduction=16) for _ in encoder_channels[1:]
            ])

            self.level_fusion = nn.Sequential(
                nn.Conv2d(256 * 5, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        # Boundary refinement
        if use_boundary_refinement:
            self.boundary_module = BoundaryRefinementModuleECA(128)
            self.boundary_classifier = nn.Conv2d(128, 1, kernel_size=1)

        # Final GC block
        self.final_gc = GlobalContextBlock(128, reduction=8)

        # Classifier
        self.classifier = nn.Conv2d(128, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _fpn_forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """FPN with GC blocks."""
        pyramid = []
        prev = None

        for i in range(len(features) - 1, -1, -1):
            lateral = self.laterals[i](features[i])

            if prev is not None:
                prev_up = F.interpolate(prev, size=lateral.shape[2:], mode='bilinear', align_corners=True)
                lateral = lateral + prev_up

            smoothed = self.smooths[i](lateral)
            smoothed = self.gc_modules[i](smoothed)

            pyramid.insert(0, smoothed)
            prev = smoothed

        return pyramid

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        input_size = x.shape[2:]
        outputs = {}

        if self.use_multiscale_input:
            encoded = self.encoder(x)
            deep_features = self.deep_fusion(encoded['deep_features'])
            base_features = encoded['features']['scale_1']
        else:
            base_features = self.encoder(x)
            deep_features = base_features[-1]

        aspp_out = self.aspp(deep_features)
        aspp_out = self.global_context(aspp_out)  # Global context enhancement

        if self.use_feature_pyramid:
            pyramid = self._fpn_forward(base_features[1:])
            target_size = base_features[1].shape[2:]
            pyramid_upsampled = []
            for p in pyramid:
                if p.shape[2:] != target_size:
                    p = F.interpolate(p, size=target_size, mode='bilinear', align_corners=True)
                pyramid_upsampled.append(p)

            aspp_up = F.interpolate(aspp_out, size=target_size, mode='bilinear', align_corners=True)
            pyramid_upsampled.append(aspp_up)

            fused = torch.cat(pyramid_upsampled, dim=1)
            fused = self.level_fusion(fused)
        else:
            fused = F.interpolate(aspp_out, scale_factor=4, mode='bilinear', align_corners=True)

        decoded = self.decoder(fused)

        if self.use_boundary_refinement:
            decoded, boundary_features = self.boundary_module(decoded)
            boundary_pred = self.boundary_classifier(boundary_features)
            boundary_pred = F.interpolate(boundary_pred, size=input_size, mode='bilinear', align_corners=True)
            outputs['boundary'] = boundary_pred

        decoded = self.final_gc(decoded)

        out = self.classifier(decoded)
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)
        outputs['segmentation'] = out

        return outputs


# =============================================================================
# Variant 4: MultiScaleFusionNet with Strip Pooling + PSA
# =============================================================================

class MultiScaleFusionNetStripPSA(nn.Module):
    """
    MultiScaleFusionNet with Strip Pooling and Polarized Self-Attention

    Innovation: Combines strip pooling for long-range dependencies
    (especially for linear structures) with polarized self-attention
    for efficient channel and spatial attention.

    Benefits:
    - Captures long-range dependencies for roads and boundaries
    - Efficient polarized attention (channel-only + spatial-only)
    - Better for linear structure detection
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        backbone: str = "resnet50",
        pretrained: bool = True,
        input_scales: List[float] = [0.5, 1.0, 2.0],
        use_multiscale_input: bool = True,
        use_feature_pyramid: bool = True,
        use_boundary_refinement: bool = True,
        dropout: float = 0.3
    ):
        super().__init__()

        self.use_multiscale_input = use_multiscale_input
        self.use_feature_pyramid = use_feature_pyramid
        self.use_boundary_refinement = use_boundary_refinement
        self.input_scales = input_scales
        self.num_classes = num_classes

        # Encoder
        if use_multiscale_input:
            self.encoder = MultiScaleEncoder(backbone, pretrained, in_channels, input_scales)
            encoder_channels = self.encoder.encoder_channels
        else:
            self.encoder = get_backbone(backbone, pretrained, in_channels)
            encoder_channels = self.encoder.channels

        # Multi-scale fusion with Strip Pooling + PSA
        if use_multiscale_input:
            self.deep_fusion = MultiScaleFusionWithStripPSA(
                num_scales=len(input_scales),
                channels=256,
                pool_size=(20, 12)
            )

        # ASPP
        aspp_in_channels = 256 if use_multiscale_input else encoder_channels[-1]
        self.aspp = ASPP(aspp_in_channels, 256, dilations=[6, 12, 18])

        # Strip pooling after ASPP
        self.aspp_strip = StripPooling(256, pool_size=(16, 16))

        # Feature Pyramid with PSA
        if use_feature_pyramid:
            self.laterals = nn.ModuleList([
                nn.Conv2d(ch, 256, kernel_size=1, bias=False)
                for ch in encoder_channels[1:]
            ])

            self.smooths = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True)
                ) for _ in encoder_channels[1:]
            ])

            # PSA at each pyramid level
            self.psa_modules = nn.ModuleList([
                PolarizedSelfAttention(256) for _ in encoder_channels[1:]
            ])

            self.level_fusion = nn.Sequential(
                nn.Conv2d(256 * 5, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            )

        # Decoder with Strip Pooling
        self.decoder = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        # Strip pooling in decoder
        self.decoder_strip = StripPooling(128, pool_size=(20, 12))

        # Boundary refinement
        if use_boundary_refinement:
            self.boundary_module = BoundaryRefinementModuleECA(128)
            self.boundary_classifier = nn.Conv2d(128, 1, kernel_size=1)

        # Final PSA
        self.final_psa = PolarizedSelfAttention(128)

        # Classifier
        self.classifier = nn.Conv2d(128, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _fpn_forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """FPN with PSA."""
        pyramid = []
        prev = None

        for i in range(len(features) - 1, -1, -1):
            lateral = self.laterals[i](features[i])

            if prev is not None:
                prev_up = F.interpolate(prev, size=lateral.shape[2:], mode='bilinear', align_corners=True)
                lateral = lateral + prev_up

            smoothed = self.smooths[i](lateral)
            smoothed = self.psa_modules[i](smoothed)

            pyramid.insert(0, smoothed)
            prev = smoothed

        return pyramid

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        input_size = x.shape[2:]
        outputs = {}

        if self.use_multiscale_input:
            encoded = self.encoder(x)
            deep_features = self.deep_fusion(encoded['deep_features'])
            base_features = encoded['features']['scale_1']
        else:
            base_features = self.encoder(x)
            deep_features = base_features[-1]

        aspp_out = self.aspp(deep_features)
        aspp_out = self.aspp_strip(aspp_out)  # Strip pooling enhancement

        if self.use_feature_pyramid:
            pyramid = self._fpn_forward(base_features[1:])
            target_size = base_features[1].shape[2:]
            pyramid_upsampled = []
            for p in pyramid:
                if p.shape[2:] != target_size:
                    p = F.interpolate(p, size=target_size, mode='bilinear', align_corners=True)
                pyramid_upsampled.append(p)

            aspp_up = F.interpolate(aspp_out, size=target_size, mode='bilinear', align_corners=True)
            pyramid_upsampled.append(aspp_up)

            fused = torch.cat(pyramid_upsampled, dim=1)
            fused = self.level_fusion(fused)
        else:
            fused = F.interpolate(aspp_out, scale_factor=4, mode='bilinear', align_corners=True)

        decoded = self.decoder(fused)
        decoded = self.decoder_strip(decoded)  # Additional strip pooling

        if self.use_boundary_refinement:
            decoded, boundary_features = self.boundary_module(decoded)
            boundary_pred = self.boundary_classifier(boundary_features)
            boundary_pred = F.interpolate(boundary_pred, size=input_size, mode='bilinear', align_corners=True)
            outputs['boundary'] = boundary_pred

        decoded = self.final_psa(decoded)

        out = self.classifier(decoded)
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)
        outputs['segmentation'] = out

        return outputs


if __name__ == "__main__":
    print("Testing MultiScaleFusionNet Variants")
    print("=" * 60)

    x = torch.randn(2, 4, 256, 256)

    # Test ECA variant
    print("\n1. Testing MultiScaleFusionNetECA:")
    model_eca = MultiScaleFusionNetECA(use_multiscale_input=False)
    outputs = model_eca(x)
    params = sum(p.numel() for p in model_eca.parameters() if p.requires_grad)
    print(f"   Segmentation: {outputs['segmentation'].shape}")
    print(f"   Parameters: {params:,}")

    # Test DCN variant
    print("\n2. Testing MultiScaleFusionNetDCN:")
    model_dcn = MultiScaleFusionNetDCN(use_multiscale_input=False)
    outputs = model_dcn(x)
    params = sum(p.numel() for p in model_dcn.parameters() if p.requires_grad)
    print(f"   Segmentation: {outputs['segmentation'].shape}")
    print(f"   Parameters: {params:,}")

    # Test GC variant
    print("\n3. Testing MultiScaleFusionNetGC:")
    model_gc = MultiScaleFusionNetGC(use_multiscale_input=False)
    outputs = model_gc(x)
    params = sum(p.numel() for p in model_gc.parameters() if p.requires_grad)
    print(f"   Segmentation: {outputs['segmentation'].shape}")
    print(f"   Parameters: {params:,}")

    # Test StripPSA variant
    print("\n4. Testing MultiScaleFusionNetStripPSA:")
    model_strip = MultiScaleFusionNetStripPSA(use_multiscale_input=False)
    outputs = model_strip(x)
    params = sum(p.numel() for p in model_strip.parameters() if p.requires_grad)
    print(f"   Segmentation: {outputs['segmentation'].shape}")
    print(f"   Parameters: {params:,}")

    print("\nAll variants tested successfully!")
