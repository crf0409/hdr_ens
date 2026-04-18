"""
Configuration file for Impervious Surface Extraction using Deep Learning
Multi-scale Feature Fusion for Building, Road, Parking Lot, and Plaza Detection
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.parent

@dataclass
class DataConfig:
    """Data configuration"""
    # Raw data paths
    mosaic_tif: Path = PROJECT_ROOT / "112处理" / "112" / "mosaic.tif"
    mosaic_envi: Path = PROJECT_ROOT / "112处理" / "112" / "mosaic2"
    rh1_envi: Path = PROJECT_ROOT / "112处理" / "112" / "RH1"
    rh2_envi: Path = PROJECT_ROOT / "112处理" / "112" / "RH2"
    boundary_dir: Path = PROJECT_ROOT / "dataset" / "raw" / "boundary"

    # Dataset paths
    dataset_root: Path = PROJECT_ROOT / "dataset"
    train_images: Path = PROJECT_ROOT / "dataset" / "training_data" / "images"
    train_labels: Path = PROJECT_ROOT / "dataset" / "training_data" / "labels"
    labels_dir: Path = PROJECT_ROOT / "dataset" / "labels"

    # Image properties (from ENVI header)
    image_width: int = 34724  # RH1 samples
    image_height: int = 33796  # RH1 lines
    num_bands: int = 4
    pixel_size: float = 0.8  # meters
    crs: str = "EPSG:32651"  # WGS 84 / UTM zone 51N

    # Tile sizes for multi-scale training
    tile_sizes: List[int] = field(default_factory=lambda: [128, 256, 512])
    default_tile_size: int = 256
    overlap: int = 64  # Overlap between tiles for inference

    # Data split ratios
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15


@dataclass
class ClassConfig:
    """Classification scheme configuration"""
    num_classes: int = 5
    class_names: List[str] = field(default_factory=lambda: [
        "Background",      # 0 - Pervious surfaces (vegetation, water, bare soil)
        "Building",        # 1 - Residential, commercial, industrial buildings
        "Road",            # 2 - Roads, sidewalks
        "Parking_Lot",     # 3 - Open parking areas
        "Plaza"            # 4 - Hardened plazas, activity grounds
    ])
    class_colors: List[Tuple[int, int, int]] = field(default_factory=lambda: [
        (0, 128, 0),       # Green - Background
        (255, 0, 0),       # Red - Building
        (128, 128, 128),   # Gray - Road
        (255, 165, 0),     # Orange - Parking Lot
        (255, 255, 0)      # Yellow - Plaza
    ])
    # Class weights for imbalanced data (can be adjusted based on actual distribution)
    class_weights: List[float] = field(default_factory=lambda: [0.5, 1.5, 1.2, 2.0, 2.0])

    # Minimum samples per class
    min_samples_per_class: int = 300
    target_samples_per_class: int = 500


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    # Backbone options: 'resnet34', 'resnet50', 'resnet101', 'efficientnet-b0'
    backbone: str = "resnet50"
    pretrained: bool = True

    # Multi-scale fusion settings
    use_multiscale_input: bool = True
    input_scales: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])

    # Feature pyramid settings
    use_feature_pyramid: bool = True
    fpn_channels: int = 256

    # Attention mechanism
    use_attention: bool = True
    attention_type: str = "se"  # 'se', 'cbam', 'self'

    # ASPP/PPM settings (for DeepLabV3+)
    aspp_dilations: List[int] = field(default_factory=lambda: [6, 12, 18])
    use_ppm: bool = True

    # Decoder settings
    decoder_channels: List[int] = field(default_factory=lambda: [256, 128, 64, 32])

    # Dropout
    dropout_rate: float = 0.3


@dataclass
class TrainingConfig:
    """Training configuration"""
    # Basic settings
    batch_size: int = 16
    num_workers: int = 8
    epochs: int = 150

    # Optimizer
    optimizer: str = "adamw"  # 'adam', 'adamw', 'sgd'
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4

    # Learning rate scheduler
    scheduler: str = "cosine"  # 'cosine', 'step', 'plateau'
    warmup_epochs: int = 5
    min_lr: float = 1e-6

    # Loss function
    loss_type: str = "combined"  # 'ce', 'dice', 'focal', 'combined'
    use_boundary_loss: bool = True
    boundary_loss_weight: float = 0.5
    focal_gamma: float = 2.0

    # Mixed precision training
    use_amp: bool = True

    # Gradient accumulation
    gradient_accumulation_steps: int = 1

    # Early stopping
    early_stopping_patience: int = 20

    # Checkpointing
    save_best_only: bool = True
    checkpoint_dir: Path = PROJECT_ROOT / "project" / "models" / "checkpoints"


@dataclass
class AugmentationConfig:
    """Data augmentation configuration"""
    # Geometric transforms
    random_rotate: bool = True
    rotate_limit: int = 45

    random_flip: bool = True
    horizontal_flip_prob: float = 0.5
    vertical_flip_prob: float = 0.5

    random_scale: bool = True
    scale_limit: Tuple[float, float] = (0.8, 1.2)

    random_crop: bool = True

    # Color transforms
    color_jitter: bool = True
    brightness_limit: float = 0.2
    contrast_limit: float = 0.2
    saturation_limit: float = 0.2

    # Noise
    gaussian_noise: bool = True
    noise_var_limit: Tuple[float, float] = (10.0, 50.0)

    # Blur
    random_blur: bool = True
    blur_limit: int = 3


@dataclass
class ExperimentConfig:
    """Experiment configuration for ablation studies"""
    experiment_name: str = "baseline"

    # Experiment variants
    experiments: dict = field(default_factory=lambda: {
        "baseline_unet": {
            "model": "unet",
            "backbone": "resnet34",
            "use_multiscale_input": False,
            "use_attention": False,
            "use_boundary_loss": False
        },
        "baseline_deeplabv3": {
            "model": "deeplabv3plus",
            "backbone": "resnet50",
            "use_multiscale_input": False,
            "use_attention": False,
            "use_boundary_loss": False
        },
        "exp1_multiscale_input": {
            "model": "unet",
            "backbone": "resnet50",
            "use_multiscale_input": True,
            "use_attention": False,
            "use_boundary_loss": False
        },
        "exp2_multiscale_feature": {
            "model": "deeplabv3plus",
            "backbone": "resnet50",
            "use_multiscale_input": False,
            "use_feature_pyramid": True,
            "use_attention": False,
            "use_boundary_loss": False
        },
        "exp3_full_resnet50": {
            "model": "multiscale_fusion",
            "backbone": "resnet50",
            "use_multiscale_input": True,
            "use_feature_pyramid": True,
            "use_attention": True,
            "use_boundary_loss": True
        },
        "exp4_full_resnet101": {
            "model": "multiscale_fusion",
            "backbone": "resnet101",
            "use_multiscale_input": True,
            "use_feature_pyramid": True,
            "use_attention": True,
            "use_boundary_loss": True
        },
        # Ablation studies
        "ablation_no_multiscale": {
            "model": "multiscale_fusion",
            "backbone": "resnet50",
            "use_multiscale_input": False,
            "use_feature_pyramid": True,
            "use_attention": True,
            "use_boundary_loss": True
        },
        "ablation_no_attention": {
            "model": "multiscale_fusion",
            "backbone": "resnet50",
            "use_multiscale_input": True,
            "use_feature_pyramid": True,
            "use_attention": False,
            "use_boundary_loss": True
        },
        "ablation_no_boundary_loss": {
            "model": "multiscale_fusion",
            "backbone": "resnet50",
            "use_multiscale_input": True,
            "use_feature_pyramid": True,
            "use_attention": True,
            "use_boundary_loss": False
        }
    })


@dataclass
class EvaluationConfig:
    """Evaluation metrics configuration"""
    metrics: List[str] = field(default_factory=lambda: [
        "overall_accuracy",
        "kappa",
        "mean_iou",
        "class_iou",
        "precision",
        "recall",
        "f1_score",
        "boundary_f1"
    ])

    # Boundary evaluation settings
    boundary_threshold: int = 3  # pixels

    # Output paths
    results_dir: Path = PROJECT_ROOT / "results"
    predictions_dir: Path = PROJECT_ROOT / "results" / "predictions"
    reports_dir: Path = PROJECT_ROOT / "results" / "accuracy_reports"


@dataclass
class ArcGISConfig:
    """ArcGIS Pro integration configuration"""
    # Model export settings
    model_definition_file: str = "model_definition.emd"
    dlpk_output_dir: Path = PROJECT_ROOT / "project" / "models"

    # Inference settings
    inference_tile_size: int = 256
    inference_batch_size: int = 16
    inference_padding: int = 64


# Global configuration instance
def get_config():
    """Get all configuration objects"""
    return {
        "data": DataConfig(),
        "classes": ClassConfig(),
        "model": ModelConfig(),
        "training": TrainingConfig(),
        "augmentation": AugmentationConfig(),
        "experiment": ExperimentConfig(),
        "evaluation": EvaluationConfig(),
        "arcgis": ArcGISConfig()
    }


if __name__ == "__main__":
    # Print configuration summary
    config = get_config()
    print("=" * 60)
    print("Impervious Surface Extraction Configuration")
    print("=" * 60)
    print(f"\nProject Root: {PROJECT_ROOT}")
    print(f"\nClasses ({config['classes'].num_classes}):")
    for i, name in enumerate(config['classes'].class_names):
        print(f"  {i}: {name}")
    print(f"\nModel: {config['model'].backbone}")
    print(f"Tile Sizes: {config['data'].tile_sizes}")
    print(f"Batch Size: {config['training'].batch_size}")
    print(f"Epochs: {config['training'].epochs}")
    print(f"\nExperiments: {len(config['experiment'].experiments)}")
    for exp_name in config['experiment'].experiments.keys():
        print(f"  - {exp_name}")
