#!/usr/bin/env python
"""
Quick start script for testing the project setup.
Verifies all components are working correctly.
"""

import sys
from pathlib import Path

# Add project to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'project' / 'scripts'))

def test_imports():
    """Test all module imports"""
    print("Testing module imports...")

    try:
        from config import get_config
        print("  ✓ config")
    except ImportError as e:
        print(f"  ✗ config: {e}")
        return False

    try:
        from dataset import ImperviousSurfaceDataset, MultiScaleDataset
        print("  ✓ dataset")
    except ImportError as e:
        print(f"  ✗ dataset: {e}")
        return False

    try:
        from models import UNet, DeepLabV3Plus, MultiScaleFusionNet
        print("  ✓ models")
    except ImportError as e:
        print(f"  ✗ models: {e}")
        return False

    try:
        from losses import CombinedLoss, DiceLoss, FocalLoss
        print("  ✓ losses")
    except ImportError as e:
        print(f"  ✗ losses: {e}")
        return False

    try:
        from evaluate import SegmentationMetrics
        print("  ✓ evaluate")
    except ImportError as e:
        print(f"  ✗ evaluate: {e}")
        return False

    try:
        from inference import TiledInference
        print("  ✓ inference")
    except ImportError as e:
        print(f"  ✗ inference: {e}")
        return False

    return True


def test_pytorch():
    """Test PyTorch and CUDA availability"""
    print("\nTesting PyTorch...")

    try:
        import torch
        print(f"  PyTorch version: {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA device: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        return True
    except Exception as e:
        print(f"  ✗ PyTorch error: {e}")
        return False


def test_models():
    """Test model creation and forward pass"""
    print("\nTesting model forward pass...")

    try:
        import torch
        from models import UNet, DeepLabV3Plus, MultiScaleFusionNet

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        x = torch.randn(2, 4, 256, 256).to(device)

        # Test U-Net
        model = UNet(in_channels=4, num_classes=5, backbone='resnet34', pretrained=False).to(device)
        with torch.no_grad():
            out = model(x)
        print(f"  ✓ U-Net: input {x.shape} -> output {out.shape}")

        # Test DeepLabV3+
        model = DeepLabV3Plus(in_channels=4, num_classes=5, backbone='resnet34', pretrained=False).to(device)
        with torch.no_grad():
            out = model(x)
        print(f"  ✓ DeepLabV3+: input {x.shape} -> output {out.shape}")

        # Test MultiScaleFusionNet
        model = MultiScaleFusionNet(
            in_channels=4, num_classes=5, backbone='resnet34',
            pretrained=False, use_multiscale_input=False
        ).to(device)
        with torch.no_grad():
            out = model(x)
        if isinstance(out, dict):
            print(f"  ✓ MultiScaleFusionNet: input {x.shape} -> seg {out['segmentation'].shape}")
        else:
            print(f"  ✓ MultiScaleFusionNet: input {x.shape} -> output {out.shape}")

        return True
    except Exception as e:
        print(f"  ✗ Model test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_config():
    """Test configuration loading"""
    print("\nTesting configuration...")

    try:
        from config import get_config

        config = get_config()

        print(f"  Project root: {config['data'].dataset_root.parent}")
        print(f"  Number of classes: {config['classes'].num_classes}")
        print(f"  Class names: {config['classes'].class_names}")
        print(f"  Tile sizes: {config['data'].tile_sizes}")
        print(f"  Number of experiments: {len(config['experiment'].experiments)}")

        return True
    except Exception as e:
        print(f"  ✗ Config test failed: {e}")
        return False


def check_data_paths():
    """Check if data paths exist"""
    print("\nChecking data paths...")

    from config import get_config
    config = get_config()

    paths = {
        'Mosaic TIF': config['data'].mosaic_tif,
        'Dataset root': config['data'].dataset_root,
        'Train images': config['data'].train_images,
        'Train labels': config['data'].train_labels,
    }

    all_exist = True
    for name, path in paths.items():
        if path.exists():
            print(f"  ✓ {name}: {path}")
        else:
            print(f"  ✗ {name}: {path} (not found)")
            all_exist = False

    return all_exist


def main():
    print("=" * 60)
    print("Impervious Surface Extraction - Quick Start Test")
    print("=" * 60)

    results = []

    results.append(("Module imports", test_imports()))
    results.append(("PyTorch", test_pytorch()))
    results.append(("Model forward pass", test_models()))
    results.append(("Configuration", test_config()))
    results.append(("Data paths", check_data_paths()))

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    all_passed = True
    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False

    if all_passed:
        print("\n✓ All tests passed! Project is ready to use.")
        print("\nNext steps:")
        print("  1. Prepare training data (see docs/README.md)")
        print("  2. Run training: python train.py --experiment baseline_unet")
        print("  3. Evaluate: python evaluate.py")
    else:
        print("\n✗ Some tests failed. Please check the errors above.")

    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
