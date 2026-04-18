"""
Backbone networks for feature extraction
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import List, Tuple


class ResNetBackbone(nn.Module):
    """
    ResNet backbone with multi-scale feature outputs.
    Returns features at 4 different scales (1/4, 1/8, 1/16, 1/32).
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        in_channels: int = 4
    ):
        super().__init__()
        self.backbone_name = backbone_name

        # Load pretrained model
        if backbone_name == "resnet34":
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            resnet = models.resnet34(weights=weights)
            self.channels = [64, 64, 128, 256, 512]
        elif backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            resnet = models.resnet50(weights=weights)
            self.channels = [64, 256, 512, 1024, 2048]
        elif backbone_name == "resnet101":
            weights = models.ResNet101_Weights.DEFAULT if pretrained else None
            resnet = models.resnet101(weights=weights)
            self.channels = [64, 256, 512, 1024, 2048]
        else:
            raise ValueError(f"Unknown backbone: {backbone_name}")

        # Modify first conv layer for 4-channel input
        if in_channels != 3:
            self.conv1 = nn.Conv2d(
                in_channels, 64,
                kernel_size=7, stride=2, padding=3, bias=False
            )
            # Initialize with pretrained weights for RGB channels
            if pretrained:
                with torch.no_grad():
                    self.conv1.weight[:, :3, :, :] = resnet.conv1.weight
                    # Initialize NIR channel as average of RGB weights
                    self.conv1.weight[:, 3:, :, :] = resnet.conv1.weight.mean(dim=1, keepdim=True)
        else:
            self.conv1 = resnet.conv1

        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1  # 1/4 scale
        self.layer2 = resnet.layer2  # 1/8 scale
        self.layer3 = resnet.layer3  # 1/16 scale
        self.layer4 = resnet.layer4  # 1/32 scale

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward pass returning multi-scale features.

        Args:
            x: Input tensor (B, C, H, W)

        Returns:
            List of feature tensors at different scales
            [conv1_out, layer1_out, layer2_out, layer3_out, layer4_out]
        """
        features = []

        # Initial conv block
        x = self.conv1(x)
        x = self.bn1(x)
        x0 = self.relu(x)  # 1/2 scale
        x = self.maxpool(x0)

        # ResNet stages
        x1 = self.layer1(x)   # 1/4 scale
        x2 = self.layer2(x1)  # 1/8 scale
        x3 = self.layer3(x2)  # 1/16 scale
        x4 = self.layer4(x3)  # 1/32 scale

        return [x0, x1, x2, x3, x4]


class EfficientNetBackbone(nn.Module):
    """
    EfficientNet backbone for feature extraction.
    """

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        pretrained: bool = True,
        in_channels: int = 4
    ):
        super().__init__()
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        effnet = efficientnet_b0(weights=weights)

        # Modify first conv for 4 channels
        original_conv = effnet.features[0][0]
        self.conv_stem = nn.Conv2d(
            in_channels, original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False
        )

        if pretrained and in_channels >= 3:
            with torch.no_grad():
                self.conv_stem.weight[:, :3, :, :] = original_conv.weight
                if in_channels > 3:
                    self.conv_stem.weight[:, 3:, :, :] = original_conv.weight.mean(dim=1, keepdim=True)

        # Store feature extractor stages
        self.bn_stem = effnet.features[0][1]
        self.act_stem = effnet.features[0][2]

        # Group layers by output stride
        self.stages = nn.ModuleList([
            effnet.features[1],  # Stage 1
            effnet.features[2],  # Stage 2
            nn.Sequential(*effnet.features[3:5]),  # Stage 3
            nn.Sequential(*effnet.features[5:7]),  # Stage 4
            nn.Sequential(*effnet.features[7:9]),  # Stage 5
        ])

        self.channels = [32, 16, 24, 40, 112, 320]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = []

        x = self.conv_stem(x)
        x = self.bn_stem(x)
        x = self.act_stem(x)
        features.append(x)

        for stage in self.stages:
            x = stage(x)
            features.append(x)

        return features


def get_backbone(
    name: str = "resnet50",
    pretrained: bool = True,
    in_channels: int = 4
) -> nn.Module:
    """
    Factory function to get backbone network.

    Args:
        name: Backbone name ('resnet34', 'resnet50', 'resnet101', 'efficientnet_b0')
        pretrained: Whether to use pretrained weights
        in_channels: Number of input channels

    Returns:
        Backbone network module
    """
    if name.startswith("resnet"):
        return ResNetBackbone(name, pretrained, in_channels)
    elif name.startswith("efficientnet"):
        return EfficientNetBackbone(name, pretrained, in_channels)
    else:
        raise ValueError(f"Unknown backbone: {name}")


if __name__ == "__main__":
    # Test backbone
    backbone = get_backbone("resnet50", pretrained=False, in_channels=4)
    x = torch.randn(2, 4, 256, 256)
    features = backbone(x)
    print("ResNet50 feature shapes:")
    for i, f in enumerate(features):
        print(f"  Stage {i}: {f.shape}")
