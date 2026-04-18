"""
U-Net implementation for semantic segmentation
Baseline model for impervious surface extraction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

from .backbones import get_backbone
from .attention import get_attention_module, SEBlock


class ConvBlock(nn.Module):
    """Double convolution block"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_bn: bool = True,
        dropout: float = 0.0
    ):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not use_bn),
            nn.BatchNorm2d(out_channels) if use_bn else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=not use_bn),
            nn.BatchNorm2d(out_channels) if use_bn else nn.Identity(),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))

        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DecoderBlock(nn.Module):
    """Decoder block with skip connection"""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_attention: bool = False,
        attention_type: str = "se"
    ):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_channels, in_channels // 2,
            kernel_size=2, stride=2
        )
        self.conv = ConvBlock(
            in_channels // 2 + skip_channels,
            out_channels
        )

        self.attention = None
        if use_attention:
            self.attention = get_attention_module(attention_type, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)

        # Handle size mismatch
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)

        # Concatenate skip connection
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)

        if self.attention is not None:
            x = self.attention(x)

        return x


class UNet(nn.Module):
    """
    U-Net with configurable backbone and attention mechanism.

    Args:
        in_channels: Number of input channels (4 for RGBNIR)
        num_classes: Number of output classes
        backbone: Backbone name ('resnet34', 'resnet50', 'resnet101')
        pretrained: Use pretrained backbone weights
        use_attention: Enable attention modules in decoder
        attention_type: Type of attention ('se', 'cbam', 'self')
        dropout: Dropout rate
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        backbone: str = "resnet50",
        pretrained: bool = True,
        use_attention: bool = False,
        attention_type: str = "se",
        dropout: float = 0.3
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        # Encoder (backbone)
        self.encoder = get_backbone(backbone, pretrained, in_channels)
        encoder_channels = self.encoder.channels

        # Center block
        self.center = ConvBlock(
            encoder_channels[-1],
            encoder_channels[-1] * 2,
            dropout=dropout
        )

        # Decoder
        decoder_channels = [256, 128, 64, 32]
        self.decoder4 = DecoderBlock(
            encoder_channels[-1] * 2, encoder_channels[-1],
            decoder_channels[0], use_attention, attention_type
        )
        self.decoder3 = DecoderBlock(
            decoder_channels[0], encoder_channels[-2],
            decoder_channels[1], use_attention, attention_type
        )
        self.decoder2 = DecoderBlock(
            decoder_channels[1], encoder_channels[-3],
            decoder_channels[2], use_attention, attention_type
        )
        self.decoder1 = DecoderBlock(
            decoder_channels[2], encoder_channels[-4],
            decoder_channels[3], use_attention, attention_type
        )

        # Final upsampling and classification
        self.final_upsample = nn.Sequential(
            nn.ConvTranspose2d(decoder_channels[3], decoder_channels[3], kernel_size=2, stride=2),
            ConvBlock(decoder_channels[3], decoder_channels[3])
        )

        self.classifier = nn.Conv2d(decoder_channels[3], num_classes, kernel_size=1)

        # Initialize weights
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        features = self.encoder(x)  # [x0, x1, x2, x3, x4]

        # Center
        center = self.center(features[-1])

        # Decoder with skip connections
        d4 = self.decoder4(center, features[-1])
        d3 = self.decoder3(d4, features[-2])
        d2 = self.decoder2(d3, features[-3])
        d1 = self.decoder1(d2, features[-4])

        # Final upsampling
        out = self.final_upsample(d1)

        # Handle size to match input
        if out.shape[2:] != x.shape[2:]:
            out = F.interpolate(out, size=x.shape[2:], mode='bilinear', align_corners=True)

        # Classification
        out = self.classifier(out)

        return out

    def get_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Get intermediate features for visualization or multi-task learning"""
        features = self.encoder(x)
        center = self.center(features[-1])
        d4 = self.decoder4(center, features[-1])
        d3 = self.decoder3(d4, features[-2])
        d2 = self.decoder2(d3, features[-3])
        d1 = self.decoder1(d2, features[-4])
        return [d1, d2, d3, d4, center]


class UNetMultiScale(nn.Module):
    """
    U-Net with multi-scale input fusion.
    Processes input at multiple scales and fuses predictions.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        backbone: str = "resnet50",
        pretrained: bool = True,
        scales: List[float] = [0.5, 1.0, 2.0],
        use_attention: bool = True,
        attention_type: str = "se"
    ):
        super().__init__()
        self.scales = scales
        self.num_scales = len(scales)

        # Shared encoder-decoder for all scales
        self.unet = UNet(
            in_channels=in_channels,
            num_classes=num_classes,
            backbone=backbone,
            pretrained=pretrained,
            use_attention=use_attention,
            attention_type=attention_type
        )

        # Scale fusion layer
        self.scale_fusion = nn.Sequential(
            nn.Conv2d(num_classes * len(scales), num_classes * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_classes * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_classes * 2, num_classes, kernel_size=1)
        )

        # Learnable scale weights
        self.scale_weights = nn.Parameter(torch.ones(len(scales)) / len(scales))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        multi_scale_outputs = []

        for scale in self.scales:
            if scale != 1.0:
                # Resize input
                scaled_h = int(h * scale)
                scaled_w = int(w * scale)
                scaled_x = F.interpolate(x, size=(scaled_h, scaled_w), mode='bilinear', align_corners=True)
            else:
                scaled_x = x

            # Forward pass
            out = self.unet(scaled_x)

            # Resize output back to original size
            if scale != 1.0:
                out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=True)

            multi_scale_outputs.append(out)

        # Weighted fusion
        weights = F.softmax(self.scale_weights, dim=0)
        weighted_out = sum(w * o for w, o in zip(weights, multi_scale_outputs))

        # Concatenate and fuse
        concat_out = torch.cat(multi_scale_outputs, dim=1)
        fused_out = self.scale_fusion(concat_out)

        # Combine weighted and fused outputs
        final_out = 0.5 * weighted_out + 0.5 * fused_out

        return final_out


if __name__ == "__main__":
    # Test U-Net
    model = UNet(in_channels=4, num_classes=5, backbone="resnet50", use_attention=True)
    x = torch.randn(2, 4, 256, 256)
    out = model(x)
    print(f"U-Net: Input {x.shape} -> Output {out.shape}")

    # Test multi-scale U-Net
    model_ms = UNetMultiScale(in_channels=4, num_classes=5, backbone="resnet34")
    out_ms = model_ms(x)
    print(f"U-Net MultiScale: Input {x.shape} -> Output {out_ms.shape}")

    # Parameter count
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"U-Net parameters: {params:,}")
