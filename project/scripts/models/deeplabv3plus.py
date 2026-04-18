"""
DeepLabV3+ implementation for semantic segmentation
With ASPP module and encoder-decoder structure
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

from .backbones import get_backbone
from .attention import get_attention_module


class ASPPConv(nn.Module):
    """ASPP convolution with specified dilation rate"""

    def __init__(self, in_channels: int, out_channels: int, dilation: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=dilation, dilation=dilation, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ASPPPooling(nn.Module):
    """ASPP global average pooling branch"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[2:]
        out = self.conv(x)
        return F.interpolate(out, size=size, mode='bilinear', align_corners=True)


class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling module.
    Captures multi-scale context through parallel dilated convolutions.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 256,
        dilations: List[int] = [6, 12, 18]
    ):
        super().__init__()

        modules = []

        # 1x1 convolution
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))

        # Dilated convolutions
        for dilation in dilations:
            modules.append(ASPPConv(in_channels, out_channels, dilation))

        # Global pooling
        modules.append(ASPPPooling(in_channels, out_channels))

        self.convs = nn.ModuleList(modules)

        # Project concatenated features
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * (len(dilations) + 2), out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for conv in self.convs:
            outputs.append(conv(x))

        return self.project(torch.cat(outputs, dim=1))


class PPM(nn.Module):
    """
    Pyramid Pooling Module from PSPNet.
    Alternative to ASPP for multi-scale context.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 256,
        pool_sizes: List[int] = [1, 2, 3, 6]
    ):
        super().__init__()

        self.stages = nn.ModuleList()
        for pool_size in pool_sizes:
            self.stages.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(pool_size),
                nn.Conv2d(in_channels, out_channels // len(pool_sizes), kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels // len(pool_sizes)),
                nn.ReLU(inplace=True)
            ))

        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels + out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[2:]
        outputs = [x]

        for stage in self.stages:
            out = stage(x)
            out = F.interpolate(out, size=size, mode='bilinear', align_corners=True)
            outputs.append(out)

        return self.bottleneck(torch.cat(outputs, dim=1))


class DeepLabV3PlusDecoder(nn.Module):
    """DeepLabV3+ decoder with low-level feature fusion"""

    def __init__(
        self,
        low_level_channels: int,
        encoder_channels: int,
        out_channels: int = 256,
        use_attention: bool = False,
        attention_type: str = "se"
    ):
        super().__init__()

        # Low-level feature projection
        self.low_level_conv = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )

        # Decoder convolutions
        self.decoder = nn.Sequential(
            nn.Conv2d(encoder_channels + 48, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.attention = None
        if use_attention:
            self.attention = get_attention_module(attention_type, out_channels)

    def forward(self, high_level: torch.Tensor, low_level: torch.Tensor) -> torch.Tensor:
        # Project low-level features
        low_level = self.low_level_conv(low_level)

        # Upsample high-level features
        high_level = F.interpolate(
            high_level, size=low_level.shape[2:],
            mode='bilinear', align_corners=True
        )

        # Concatenate and decode
        x = torch.cat([high_level, low_level], dim=1)
        x = self.decoder(x)

        if self.attention is not None:
            x = self.attention(x)

        return x


class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ for semantic segmentation.

    Args:
        in_channels: Number of input channels
        num_classes: Number of output classes
        backbone: Backbone network name
        pretrained: Use pretrained backbone
        aspp_dilations: Dilation rates for ASPP
        use_ppm: Use PPM instead of ASPP
        use_attention: Enable attention in decoder
        attention_type: Type of attention module
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        backbone: str = "resnet50",
        pretrained: bool = True,
        aspp_dilations: List[int] = [6, 12, 18],
        use_ppm: bool = False,
        use_attention: bool = False,
        attention_type: str = "se",
        output_stride: int = 16
    ):
        super().__init__()
        self.output_stride = output_stride

        # Encoder
        self.encoder = get_backbone(backbone, pretrained, in_channels)
        encoder_channels = self.encoder.channels

        # ASPP or PPM
        if use_ppm:
            self.aspp = PPM(encoder_channels[-1], 256)
        else:
            self.aspp = ASPP(encoder_channels[-1], 256, aspp_dilations)

        # Decoder
        # Use layer1 output as low-level features (1/4 scale)
        self.decoder = DeepLabV3PlusDecoder(
            low_level_channels=encoder_channels[1],  # layer1 channels
            encoder_channels=256,
            out_channels=256,
            use_attention=use_attention,
            attention_type=attention_type
        )

        # Classifier
        self.classifier = nn.Conv2d(256, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]

        # Encoder
        features = self.encoder(x)

        # ASPP on deepest features
        aspp_out = self.aspp(features[-1])

        # Decoder with low-level feature fusion
        decoder_out = self.decoder(aspp_out, features[1])

        # Classifier
        out = self.classifier(decoder_out)

        # Upsample to input size
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)

        return out

    def get_backbone_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Get backbone features for visualization"""
        return self.encoder(x)


class DeepLabV3PlusMultiScale(nn.Module):
    """
    DeepLabV3+ with multi-scale feature pyramid.
    Fuses features from multiple encoder levels.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        backbone: str = "resnet50",
        pretrained: bool = True,
        use_attention: bool = True,
        attention_type: str = "se"
    ):
        super().__init__()

        # Encoder
        self.encoder = get_backbone(backbone, pretrained, in_channels)
        encoder_channels = self.encoder.channels

        # Multi-level ASPP
        self.aspp4 = ASPP(encoder_channels[-1], 256, [6, 12, 18])
        self.aspp3 = ASPP(encoder_channels[-2], 128, [3, 6, 9])

        # Feature Pyramid Network style lateral connections
        self.lateral4 = nn.Conv2d(256, 128, kernel_size=1)
        self.lateral3 = nn.Conv2d(128, 128, kernel_size=1)
        self.lateral2 = nn.Conv2d(encoder_channels[-3], 128, kernel_size=1)
        self.lateral1 = nn.Conv2d(encoder_channels[-4], 64, kernel_size=1)

        # Smooth layers
        self.smooth4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.smooth3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.smooth2 = nn.Conv2d(128, 64, kernel_size=3, padding=1)

        # Feature fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(128 + 128 + 64 + 64, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )

        if use_attention:
            self.attention = get_attention_module(attention_type, 256)
        else:
            self.attention = None

        # Classifier
        self.classifier = nn.Conv2d(256, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]

        # Encoder features
        features = self.encoder(x)
        # features: [x0(1/2), x1(1/4), x2(1/8), x3(1/16), x4(1/32)]

        # Multi-level ASPP
        p4 = self.aspp4(features[-1])  # 1/32
        p3 = self.aspp3(features[-2])  # 1/16

        # FPN-style top-down pathway
        p4_lateral = self.lateral4(p4)
        p4_up = F.interpolate(p4_lateral, size=features[-2].shape[2:], mode='bilinear', align_corners=True)
        p3_lateral = self.lateral3(p3)
        p3_fused = self.smooth4(p4_up + p3_lateral)

        p3_up = F.interpolate(p3_fused, size=features[-3].shape[2:], mode='bilinear', align_corners=True)
        p2_lateral = self.lateral2(features[-3])
        p2_fused = self.smooth3(p3_up + p2_lateral)

        p2_up = F.interpolate(p2_fused, size=features[-4].shape[2:], mode='bilinear', align_corners=True)
        p1_lateral = self.lateral1(features[-4])
        p1_fused = self.smooth2(p2_up + p1_lateral)

        # Upsample all to same scale (1/4)
        target_size = features[-4].shape[2:]
        p4_out = F.interpolate(p4_lateral, size=target_size, mode='bilinear', align_corners=True)
        p3_out = F.interpolate(p3_fused, size=target_size, mode='bilinear', align_corners=True)
        p2_out = F.interpolate(p2_fused, size=target_size, mode='bilinear', align_corners=True)
        p1_out = p1_fused

        # Concatenate multi-scale features
        fused = torch.cat([p4_out, p3_out, p2_out, p1_out], dim=1)
        fused = self.fusion(fused)

        if self.attention is not None:
            fused = self.attention(fused)

        # Classify and upsample
        out = self.classifier(fused)
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)

        return out


if __name__ == "__main__":
    # Test DeepLabV3+
    model = DeepLabV3Plus(
        in_channels=4,
        num_classes=5,
        backbone="resnet50",
        use_attention=True
    )
    x = torch.randn(2, 4, 256, 256)
    out = model(x)
    print(f"DeepLabV3+: Input {x.shape} -> Output {out.shape}")

    # Test multi-scale version
    model_ms = DeepLabV3PlusMultiScale(
        in_channels=4,
        num_classes=5,
        backbone="resnet50",
        use_attention=True
    )
    out_ms = model_ms(x)
    print(f"DeepLabV3+ MultiScale: Input {x.shape} -> Output {out_ms.shape}")

    # Parameter count
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params_ms = sum(p.numel() for p in model_ms.parameters() if p.requires_grad)
    print(f"DeepLabV3+ parameters: {params:,}")
    print(f"DeepLabV3+ MultiScale parameters: {params_ms:,}")
