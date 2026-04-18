"""
Deep Learning Models for Impervious Surface Extraction
"""

from .unet import UNet
from .deeplabv3plus import DeepLabV3Plus
from .multiscale_fusion import MultiScaleFusionNet
from .attention import SEBlock, CBAM, SelfAttention, ECABlock
from .backbones import get_backbone
from .baselines import FCN, PSPNet, SegNet, HRNetSeg, EfficientUNet

# Innovative variant models
from .multiscale_fusion_variants import (
    MultiScaleFusionNetECA,
    MultiScaleFusionNetDCN,
    MultiScaleFusionNetGC,
    MultiScaleFusionNetStripPSA
)

__all__ = [
    # Main models
    'UNet',
    'DeepLabV3Plus',
    'MultiScaleFusionNet',
    # Innovative variant models
    'MultiScaleFusionNetECA',
    'MultiScaleFusionNetDCN',
    'MultiScaleFusionNetGC',
    'MultiScaleFusionNetStripPSA',
    # Baseline models
    'FCN',
    'PSPNet',
    'SegNet',
    'HRNetSeg',
    'EfficientUNet',
    # Components
    'SEBlock',
    'CBAM',
    'SelfAttention',
    'ECABlock',
    'get_backbone'
]
