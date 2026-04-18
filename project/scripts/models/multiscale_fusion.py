"""
Multi-Scale Feature Fusion Network for Impervious Surface Extraction

This module implements the innovative multi-scale feature fusion strategy:
1. Multi-scale input processing (different tile sizes)
2. Feature pyramid with attention-guided fusion
3. Adaptive scale weighting mechanism
4. Boundary-aware feature enhancement

Key innovations:
- Spatial multi-scale: Different input scales capture different context levels
- Feature multi-scale: Pyramid fusion of encoder features at different depths
- Adaptive fusion: Learnable weights for combining multi-scale features
- Boundary enhancement: Special attention to class boundaries
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict

from .backbones import get_backbone
from .attention import SEBlock, CBAM, SelfAttention, ScaleAttention, get_attention_module
from .deeplabv3plus import ASPP, PPM


class BoundaryRefinementModule(nn.Module):
    """
    Module for enhancing boundary detection.
    Uses gradient-like operations to emphasize edges.
    """

    def __init__(self, channels: int):
        super().__init__()

        # Sobel-like edge detection kernels
        self.edge_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)

        # Boundary feature enhancement
        self.enhance = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        # Attention for boundary regions
        self.boundary_attention = SEBlock(channels)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            enhanced_features: Features with enhanced boundaries
            boundary_map: Predicted boundary probability map
        """
        # Edge detection
        edges = self.edge_conv(x)

        # Combine original and edge features
        combined = torch.cat([x, edges], dim=1)
        enhanced = self.enhance(combined)

        # Apply boundary attention
        boundary_features = self.boundary_attention(enhanced)

        # Residual connection
        output = x + boundary_features

        return output, enhanced


class MultiScaleEncoder(nn.Module):
    """
    Encoder that processes input at multiple scales simultaneously.
    """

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

        # Shared backbone
        self.backbone = get_backbone(backbone, pretrained, in_channels)
        self.encoder_channels = self.backbone.channels

        # Scale-specific adaptation layers
        self.scale_adapters = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.encoder_channels[-1], 256, kernel_size=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True)
            ) for _ in scales
        ])

    def forward(self, x: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        """
        Process input at multiple scales.

        Returns:
            Dictionary with 'features' (list of multi-scale features at each level)
            and 'deep_features' (adapted deep features for each scale)
        """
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

            # Extract features
            features = self.backbone(scaled_x)
            all_features[f'scale_{i}'] = features

            # Adapt deep features
            adapted = self.scale_adapters[i](features[-1])
            if scale != 1.0:
                # Resize to base scale
                target_h = h // 32  # Assuming output stride of 32
                target_w = w // 32
                adapted = F.interpolate(adapted, size=(target_h, target_w), mode='bilinear', align_corners=True)
            deep_features.append(adapted)

        return {
            'features': all_features,
            'deep_features': deep_features
        }


class AdaptiveFeatureFusion(nn.Module):
    """
    Adaptively fuses features from multiple scales using learned attention weights.
    """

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


class FeaturePyramidDecoder(nn.Module):
    """
    Feature Pyramid Network style decoder with attention at each level.
    """

    def __init__(
        self,
        encoder_channels: List[int],
        decoder_channels: int = 256,
        use_attention: bool = True,
        attention_type: str = "se"
    ):
        super().__init__()

        # Lateral connections (1x1 conv to match channels)
        self.laterals = nn.ModuleList([
            nn.Conv2d(ch, decoder_channels, kernel_size=1, bias=False)
            for ch in encoder_channels
        ])

        # Smooth layers (3x3 conv after addition)
        self.smooths = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(decoder_channels, decoder_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(decoder_channels),
                nn.ReLU(inplace=True)
            ) for _ in encoder_channels
        ])

        # Attention modules
        self.attention_modules = nn.ModuleList()
        if use_attention:
            for _ in encoder_channels:
                self.attention_modules.append(get_attention_module(attention_type, decoder_channels))
        else:
            self.attention_modules = [None] * len(encoder_channels)

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Build feature pyramid from encoder features.

        Args:
            features: List of encoder features [shallow -> deep]

        Returns:
            List of pyramid features at each level
        """
        # Start from deepest level
        pyramid = []
        prev = None

        for i in range(len(features) - 1, -1, -1):
            lateral = self.laterals[i](features[i])

            if prev is not None:
                # Upsample previous level and add
                prev_up = F.interpolate(prev, size=lateral.shape[2:], mode='bilinear', align_corners=True)
                lateral = lateral + prev_up

            # Smooth
            smoothed = self.smooths[i](lateral)

            # Attention
            if self.attention_modules[i] is not None:
                smoothed = self.attention_modules[i](smoothed)

            pyramid.insert(0, smoothed)
            prev = smoothed

        return pyramid


class MultiScaleFusionNet(nn.Module):
    """
    Multi-Scale Feature Fusion Network for Impervious Surface Extraction.

    This is the main innovative model combining:
    1. Multi-scale input processing
    2. Feature pyramid with attention
    3. Adaptive scale fusion
    4. Boundary refinement

    Args:
        in_channels: Number of input channels (4 for RGBNIR)
        num_classes: Number of output classes (5: background, building, road, parking, plaza)
        backbone: Backbone network name
        pretrained: Use pretrained weights
        input_scales: Scales for multi-scale input processing
        use_multiscale_input: Enable multi-scale input fusion
        use_feature_pyramid: Enable feature pyramid decoder
        use_attention: Enable attention modules
        attention_type: Type of attention ('se', 'cbam', 'self')
        use_boundary_refinement: Enable boundary refinement module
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
        use_attention: bool = True,
        attention_type: str = "se",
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

        # Multi-scale deep feature fusion
        if use_multiscale_input:
            self.deep_fusion = AdaptiveFeatureFusion(
                num_scales=len(input_scales),
                channels=256,
                fusion_type="attention"
            )

        # ASPP for multi-scale context
        aspp_in_channels = 256 if use_multiscale_input else encoder_channels[-1]
        self.aspp = ASPP(aspp_in_channels, 256, dilations=[6, 12, 18])

        # Feature Pyramid Decoder
        if use_feature_pyramid:
            self.fpn = FeaturePyramidDecoder(
                encoder_channels[1:],  # Skip first (conv1 output)
                decoder_channels=256,
                use_attention=use_attention,
                attention_type=attention_type
            )

            # Multi-level fusion
            # 4 FPN levels + 1 ASPP output = 5 feature maps of 256 channels each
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
            self.boundary_module = BoundaryRefinementModule(128)
            self.boundary_classifier = nn.Conv2d(128, 1, kernel_size=1)  # Binary boundary

        # Final attention
        if use_attention:
            self.final_attention = get_attention_module(attention_type, 128)
        else:
            self.final_attention = None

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
        """
        Forward pass.

        Args:
            x: Input tensor (B, C, H, W)

        Returns:
            Dictionary with:
                'segmentation': Main segmentation output
                'boundary': Boundary prediction (if enabled)
        """
        input_size = x.shape[2:]
        outputs = {}

        # Encode
        if self.use_multiscale_input:
            encoded = self.encoder(x)
            # Fuse multi-scale deep features
            deep_features = self.deep_fusion(encoded['deep_features'])
            # Get features from base scale for FPN
            base_features = encoded['features']['scale_1']  # Scale 1.0
        else:
            base_features = self.encoder(x)
            deep_features = base_features[-1]

        # ASPP
        aspp_out = self.aspp(deep_features)

        # Feature Pyramid
        if self.use_feature_pyramid:
            # Build pyramid from encoder features (skip first which is conv1)
            pyramid = self.fpn(base_features[1:])

            # Upsample all to same size (1/4 of input)
            target_size = base_features[1].shape[2:]
            pyramid_upsampled = []
            for p in pyramid:
                if p.shape[2:] != target_size:
                    p = F.interpolate(p, size=target_size, mode='bilinear', align_corners=True)
                pyramid_upsampled.append(p)

            # Add ASPP output
            aspp_up = F.interpolate(aspp_out, size=target_size, mode='bilinear', align_corners=True)
            pyramid_upsampled.append(aspp_up)

            # Fuse all levels
            fused = torch.cat(pyramid_upsampled, dim=1)
            fused = self.level_fusion(fused)
        else:
            # Simple upsampling
            fused = F.interpolate(aspp_out, scale_factor=4, mode='bilinear', align_corners=True)

        # Decode
        decoded = self.decoder(fused)

        # Boundary refinement
        if self.use_boundary_refinement:
            decoded, boundary_features = self.boundary_module(decoded)
            boundary_pred = self.boundary_classifier(boundary_features)
            boundary_pred = F.interpolate(boundary_pred, size=input_size, mode='bilinear', align_corners=True)
            # 输出 logits，在 loss 中使用 binary_cross_entropy_with_logits
            # 推理时需要手动应用 sigmoid
            outputs['boundary'] = boundary_pred

        # Final attention
        if self.final_attention is not None:
            decoded = self.final_attention(decoded)

        # Classify
        out = self.classifier(decoded)
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)
        outputs['segmentation'] = out

        return outputs

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Simplified forward for inference, returns only segmentation"""
        outputs = self.forward(x)
        return outputs['segmentation']


class MultiScaleFusionNetLite(nn.Module):
    """
    Lighter version of MultiScaleFusionNet for faster training/inference.
    Uses fewer parameters while maintaining multi-scale capability.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        backbone: str = "resnet34",
        pretrained: bool = True,
        use_attention: bool = True
    ):
        super().__init__()

        self.encoder = get_backbone(backbone, pretrained, in_channels)
        encoder_channels = self.encoder.channels

        # Simplified ASPP
        self.aspp = nn.Sequential(
            nn.Conv2d(encoder_channels[-1], 256, kernel_size=3, padding=6, dilation=6, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=12, dilation=12, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        # Simple skip connections
        self.skip3 = nn.Conv2d(encoder_channels[-2], 64, kernel_size=1)
        self.skip2 = nn.Conv2d(encoder_channels[-3], 32, kernel_size=1)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(256 + 64 + 32, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        if use_attention:
            self.attention = SEBlock(64)
        else:
            self.attention = None

        self.classifier = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]

        features = self.encoder(x)

        # ASPP on deepest
        out = self.aspp(features[-1])

        # Upsample and combine skips
        target_size = features[-3].shape[2:]

        out = F.interpolate(out, size=target_size, mode='bilinear', align_corners=True)
        skip3 = self.skip3(features[-2])
        skip3 = F.interpolate(skip3, size=target_size, mode='bilinear', align_corners=True)
        skip2 = self.skip2(features[-3])

        out = torch.cat([out, skip3, skip2], dim=1)
        out = self.decoder(out)

        if self.attention is not None:
            out = self.attention(out)

        out = self.classifier(out)
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)

        return out


if __name__ == "__main__":
    # Test MultiScaleFusionNet
    print("Testing MultiScaleFusionNet...")

    model = MultiScaleFusionNet(
        in_channels=4,
        num_classes=5,
        backbone="resnet50",
        use_multiscale_input=True,
        use_feature_pyramid=True,
        use_attention=True,
        use_boundary_refinement=True
    )

    x = torch.randn(2, 4, 256, 256)
    outputs = model(x)

    print(f"Input: {x.shape}")
    print(f"Segmentation output: {outputs['segmentation'].shape}")
    if 'boundary' in outputs:
        print(f"Boundary output: {outputs['boundary'].shape}")

    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {params:,}")

    # Test lite version
    print("\nTesting MultiScaleFusionNetLite...")
    model_lite = MultiScaleFusionNetLite(
        in_channels=4,
        num_classes=5,
        backbone="resnet34"
    )
    out_lite = model_lite(x)
    print(f"Lite output: {out_lite.shape}")

    params_lite = sum(p.numel() for p in model_lite.parameters() if p.requires_grad)
    print(f"Lite parameters: {params_lite:,}")
