"""
Additional Baseline Models for Semantic Segmentation

Includes:
- FCN (Fully Convolutional Network)
- PSPNet (Pyramid Scene Parsing Network)
- SegNet (Encoder-Decoder with pooling indices)
- HRNet-style (High Resolution Network)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import torchvision.models as models

from .backbones import get_backbone, ResNetBackbone


class FCN(nn.Module):
    """
    Fully Convolutional Network for Semantic Segmentation
    Based on: Long et al., "Fully Convolutional Networks for Semantic Segmentation"

    Implements FCN-8s with skip connections from pool3 and pool4.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        backbone: str = "resnet50",
        pretrained: bool = True
    ):
        super().__init__()

        self.backbone = get_backbone(backbone, pretrained, in_channels)
        encoder_channels = self.backbone.channels

        # 1x1 convolutions for score layers
        self.score_layer4 = nn.Conv2d(encoder_channels[-1], num_classes, kernel_size=1)
        self.score_layer3 = nn.Conv2d(encoder_channels[-2], num_classes, kernel_size=1)
        self.score_layer2 = nn.Conv2d(encoder_channels[-3], num_classes, kernel_size=1)

        # Upsampling layers
        self.upsample2x = nn.ConvTranspose2d(
            num_classes, num_classes, kernel_size=4, stride=2, padding=1, bias=False
        )
        self.upsample8x = nn.ConvTranspose2d(
            num_classes, num_classes, kernel_size=16, stride=8, padding=4, bias=False
        )

        self._init_weights()

    def _init_weights(self):
        for m in [self.score_layer4, self.score_layer3, self.score_layer2]:
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]

        # Encoder
        features = self.backbone(x)
        # features: [x0, x1, x2, x3, x4] at scales [1/2, 1/4, 1/8, 1/16, 1/32]

        # FCN-8s: fuse pool3, pool4, pool5
        score4 = self.score_layer4(features[-1])  # 1/32
        score4_up = self.upsample2x(score4)       # 1/16

        score3 = self.score_layer3(features[-2])  # 1/16
        fused = score3 + score4_up
        fused_up = self.upsample2x(fused)         # 1/8

        score2 = self.score_layer2(features[-3])  # 1/8
        fused = score2 + fused_up

        # Final upsample
        out = self.upsample8x(fused)
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)

        return out


class PSPNet(nn.Module):
    """
    Pyramid Scene Parsing Network
    Based on: Zhao et al., "Pyramid Scene Parsing Network"

    Uses Pyramid Pooling Module (PPM) to capture multi-scale context.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        backbone: str = "resnet50",
        pretrained: bool = True,
        pool_sizes: List[int] = [1, 2, 3, 6],
        dropout: float = 0.1
    ):
        super().__init__()

        self.backbone = get_backbone(backbone, pretrained, in_channels)
        encoder_channels = self.backbone.channels

        # Pyramid Pooling Module
        self.ppm = PyramidPoolingModule(
            in_channels=encoder_channels[-1],
            pool_sizes=pool_sizes,
            out_channels=encoder_channels[-1] // 4
        )

        ppm_out_channels = encoder_channels[-1] + len(pool_sizes) * (encoder_channels[-1] // 4)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(ppm_out_channels, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(512, num_classes, kernel_size=1)
        )

        # Auxiliary classifier (for deep supervision during training)
        self.aux_classifier = nn.Sequential(
            nn.Conv2d(encoder_channels[-2], 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )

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
        input_size = x.shape[2:]

        # Encoder
        features = self.backbone(x)

        # PPM
        ppm_out = self.ppm(features[-1])

        # Decoder
        out = self.decoder(ppm_out)
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)

        return out


class PyramidPoolingModule(nn.Module):
    """Pyramid Pooling Module for PSPNet"""

    def __init__(
        self,
        in_channels: int,
        pool_sizes: List[int] = [1, 2, 3, 6],
        out_channels: int = 512
    ):
        super().__init__()

        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(pool_size),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ) for pool_size in pool_sizes
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]

        pyramids = [x]
        for stage in self.stages:
            out = stage(x)
            out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=True)
            pyramids.append(out)

        return torch.cat(pyramids, dim=1)


class SegNet(nn.Module):
    """
    SegNet: A Deep Convolutional Encoder-Decoder Architecture
    Based on: Badrinarayanan et al., "SegNet: A Deep Convolutional Encoder-Decoder Architecture"

    Uses pooling indices from encoder for upsampling in decoder.
    Simplified version using ResNet backbone.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        backbone: str = "resnet34",
        pretrained: bool = True
    ):
        super().__init__()

        self.backbone = get_backbone(backbone, pretrained, in_channels)
        encoder_channels = self.backbone.channels

        # Decoder blocks (mirror of encoder)
        self.decoder4 = DecoderBlock(encoder_channels[-1], encoder_channels[-2])
        self.decoder3 = DecoderBlock(encoder_channels[-2], encoder_channels[-3])
        self.decoder2 = DecoderBlock(encoder_channels[-3], encoder_channels[-4])
        self.decoder1 = DecoderBlock(encoder_channels[-4], 64)

        # Final conv
        self.final = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]

        # Encoder
        features = self.backbone(x)

        # Decoder with upsampling
        d4 = self.decoder4(features[-1], features[-2].shape[2:])
        d3 = self.decoder3(d4 + features[-2], features[-3].shape[2:])
        d2 = self.decoder2(d3 + features[-3], features[-4].shape[2:])
        d1 = self.decoder1(d2 + features[-4], features[0].shape[2:])

        out = self.final(d1)
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)

        return out


class DecoderBlock(nn.Module):
    """Decoder block for SegNet"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor, target_size: tuple) -> torch.Tensor:
        x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=True)
        return self.conv(x)


class HRNetSeg(nn.Module):
    """
    High-Resolution Network for Semantic Segmentation (Simplified)
    Based on: Sun et al., "Deep High-Resolution Representation Learning"

    Maintains high-resolution representations throughout.
    This is a simplified version using ResNet blocks.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        base_channels: int = 48,
        pretrained: bool = True
    ):
        super().__init__()

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # Stage 1: single branch
        self.stage1 = self._make_stage([64], [base_channels], num_blocks=4)

        # Stage 2: two branches
        self.transition1 = self._make_transition([base_channels], [base_channels, base_channels * 2])
        self.stage2 = self._make_stage(
            [base_channels, base_channels * 2],
            [base_channels, base_channels * 2],
            num_blocks=4
        )

        # Stage 3: three branches
        self.transition2 = self._make_transition(
            [base_channels, base_channels * 2],
            [base_channels, base_channels * 2, base_channels * 4]
        )
        self.stage3 = self._make_stage(
            [base_channels, base_channels * 2, base_channels * 4],
            [base_channels, base_channels * 2, base_channels * 4],
            num_blocks=4
        )

        # Stage 4: four branches
        self.transition3 = self._make_transition(
            [base_channels, base_channels * 2, base_channels * 4],
            [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        )
        self.stage4 = self._make_stage(
            [base_channels, base_channels * 2, base_channels * 4, base_channels * 8],
            [base_channels, base_channels * 2, base_channels * 4, base_channels * 8],
            num_blocks=3
        )

        # Fusion and classifier
        total_channels = base_channels + base_channels * 2 + base_channels * 4 + base_channels * 8
        self.final = nn.Sequential(
            nn.Conv2d(total_channels, total_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(total_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(total_channels, num_classes, kernel_size=1)
        )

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

    def _make_transition(self, in_channels: List[int], out_channels: List[int]) -> nn.ModuleList:
        """Create transition layers between stages"""
        transitions = nn.ModuleList()

        for i, out_ch in enumerate(out_channels):
            if i < len(in_channels):
                if in_channels[i] != out_ch:
                    transitions.append(nn.Sequential(
                        nn.Conv2d(in_channels[i], out_ch, kernel_size=3, padding=1, bias=False),
                        nn.BatchNorm2d(out_ch),
                        nn.ReLU(inplace=True)
                    ))
                else:
                    transitions.append(nn.Identity())
            else:
                # New branch: downsample from last branch
                transitions.append(nn.Sequential(
                    nn.Conv2d(in_channels[-1], out_ch, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True)
                ))

        return transitions

    def _make_stage(
        self,
        in_channels: List[int],
        out_channels: List[int],
        num_blocks: int
    ) -> nn.ModuleList:
        """Create a stage with multiple branches"""
        branches = nn.ModuleList()

        for i, (in_ch, out_ch) in enumerate(zip(in_channels, out_channels)):
            branch = nn.Sequential(*[
                BasicBlock(in_ch if j == 0 else out_ch, out_ch)
                for j in range(num_blocks)
            ])
            branches.append(branch)

        return branches

    def _fuse_branches(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """Fuse features from all branches"""
        num_branches = len(features)
        fused = []

        for i in range(num_branches):
            target_size = features[i].shape[2:]
            fused_feat = features[i].clone()

            for j in range(num_branches):
                if i != j:
                    if features[j].shape[2:] != target_size:
                        feat = F.interpolate(features[j], size=target_size, mode='bilinear', align_corners=True)
                    else:
                        feat = features[j]

                    # Adjust channels if needed
                    if feat.shape[1] != fused_feat.shape[1]:
                        feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=True)
                        # Simple channel adjustment: just add what we can
                        if feat.shape[1] > fused_feat.shape[1]:
                            feat = feat[:, :fused_feat.shape[1]]
                        else:
                            # Pad with zeros
                            pad = torch.zeros(
                                feat.shape[0],
                                fused_feat.shape[1] - feat.shape[1],
                                *feat.shape[2:],
                                device=feat.device,
                                dtype=feat.dtype
                            )
                            feat = torch.cat([feat, pad], dim=1)

                    fused_feat = fused_feat + feat

            fused.append(fused_feat)

        return fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]

        # Stem
        x = self.stem(x)

        # Stage 1
        x = [self.stage1[0](x)]

        # Transition 1 and Stage 2
        x = [trans(x[i] if i < len(x) else x[-1]) for i, trans in enumerate(self.transition1)]
        x = [branch(feat) for branch, feat in zip(self.stage2, x)]
        x = self._fuse_branches(x)

        # Transition 2 and Stage 3
        x = [trans(x[i] if i < len(x) else x[-1]) for i, trans in enumerate(self.transition2)]
        x = [branch(feat) for branch, feat in zip(self.stage3, x)]
        x = self._fuse_branches(x)

        # Transition 3 and Stage 4
        x = [trans(x[i] if i < len(x) else x[-1]) for i, trans in enumerate(self.transition3)]
        x = [branch(feat) for branch, feat in zip(self.stage4, x)]
        x = self._fuse_branches(x)

        # Upsample all to highest resolution and concatenate
        target_size = x[0].shape[2:]
        upsampled = [x[0]]
        for feat in x[1:]:
            upsampled.append(F.interpolate(feat, size=target_size, mode='bilinear', align_corners=True))

        out = torch.cat(upsampled, dim=1)
        out = self.final(out)
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)

        return out


class BasicBlock(nn.Module):
    """Basic residual block for HRNet"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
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

        out = out + identity
        out = self.relu(out)

        return out


class EfficientUNet(nn.Module):
    """
    U-Net with EfficientNet backbone
    Lightweight and efficient for smaller datasets.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 5,
        pretrained: bool = True
    ):
        super().__init__()

        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

        # Load EfficientNet backbone
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        effnet = efficientnet_b0(weights=weights)

        # Modify first conv for 4 channels
        original_conv = effnet.features[0][0]
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels, original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=False
            ),
            effnet.features[0][1],  # BatchNorm
            effnet.features[0][2]   # Activation
        )

        if pretrained and in_channels >= 3:
            with torch.no_grad():
                self.stem[0].weight[:, :3, :, :] = original_conv.weight
                if in_channels > 3:
                    self.stem[0].weight[:, 3:, :, :] = original_conv.weight.mean(dim=1, keepdim=True)

        # Encoder stages - EfficientNet-B0 channel progression:
        # stem: 32 -> enc1: 16 -> enc2: 24 -> enc3: 40 -> enc4: 80 -> enc5: 112 -> enc6: 192 -> enc7: 320
        self.enc1 = effnet.features[1]      # 16 channels, stride 1 (1/2 of input)
        self.enc2 = effnet.features[2]      # 24 channels, stride 2 (1/4 of input)
        self.enc3 = effnet.features[3]      # 40 channels, stride 2 (1/8 of input)
        self.enc4 = effnet.features[4]      # 80 channels, stride 1 (1/8 of input)
        self.enc5 = effnet.features[5]      # 112 channels, stride 2 (1/16 of input)

        # Channel definitions for decoder
        # enc5 output: 112, enc4 output: 80, enc3 output: 40, enc2 output: 24, enc1 output: 16, stem output: 32
        self.dec5 = UpBlock(112, 80)
        self.dec4 = UpBlock(80 + 80, 40)
        self.dec3 = UpBlock(40 + 40, 24)
        self.dec2 = UpBlock(24 + 24, 16)
        self.dec1 = UpBlock(16 + 16, 32)

        self.final = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]

        # Encoder
        x0 = self.stem(x)       # 32 channels, 1/2 scale
        x1 = self.enc1(x0)      # 16 channels, 1/2 scale
        x2 = self.enc2(x1)      # 24 channels, 1/4 scale
        x3 = self.enc3(x2)      # 40 channels, 1/8 scale
        x4 = self.enc4(x3)      # 80 channels, 1/8 scale (same as x3)
        x5 = self.enc5(x4)      # 112 channels, 1/16 scale

        # Decoder with skip connections
        d5 = self.dec5(x5, x4.shape[2:])                          # 80 channels
        d4 = self.dec4(torch.cat([d5, x4], dim=1), x3.shape[2:])  # 40 channels
        d3 = self.dec3(torch.cat([d4, x3], dim=1), x2.shape[2:])  # 24 channels
        d2 = self.dec2(torch.cat([d3, x2], dim=1), x1.shape[2:])  # 16 channels
        d1 = self.dec1(torch.cat([d2, x1], dim=1), x0.shape[2:])  # 32 channels

        out = self.final(d1)
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=True)

        return out


class UpBlock(nn.Module):
    """Upsampling block for EfficientUNet"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor, target_size: tuple) -> torch.Tensor:
        x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=True)
        return self.conv(x)


if __name__ == "__main__":
    # Test all models
    x = torch.randn(2, 4, 256, 256)

    models_to_test = [
        ("FCN", FCN(in_channels=4, num_classes=5, backbone="resnet34")),
        ("PSPNet", PSPNet(in_channels=4, num_classes=5, backbone="resnet50")),
        ("SegNet", SegNet(in_channels=4, num_classes=5, backbone="resnet34")),
        ("HRNetSeg", HRNetSeg(in_channels=4, num_classes=5, base_channels=32)),
        ("EfficientUNet", EfficientUNet(in_channels=4, num_classes=5)),
    ]

    print("Testing baseline models:")
    print("-" * 50)

    for name, model in models_to_test:
        try:
            out = model(x)
            params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"{name:15s} | Output: {str(out.shape):20s} | Params: {params:,}")
        except Exception as e:
            print(f"{name:15s} | Error: {e}")

    print("-" * 50)
