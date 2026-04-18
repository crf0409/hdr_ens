"""
Visualization utilities for:
- Training progress
- Prediction results
- Comparison across experiments
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import json
import pandas as pd
import rasterio


# Class colors for visualization
CLASS_COLORS = {
    0: (0, 128, 0),       # Green - Background
    1: (255, 0, 0),       # Red - Building
    2: (128, 128, 128),   # Gray - Road
    3: (255, 165, 0),     # Orange - Parking Lot
    4: (255, 255, 0)      # Yellow - Plaza
}

CLASS_NAMES = {
    0: 'Background',
    1: 'Building',
    2: 'Road',
    3: 'Parking Lot',
    4: 'Plaza'
}


def colorize_prediction(prediction: np.ndarray) -> np.ndarray:
    """
    Convert class prediction to RGB image.

    Args:
        prediction: 2D array of class indices

    Returns:
        RGB image array (H, W, 3)
    """
    h, w = prediction.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id, color in CLASS_COLORS.items():
        mask = prediction == class_id
        rgb[mask] = color

    return rgb


def create_legend():
    """Create legend for class colors"""
    patches = []
    for class_id, color in CLASS_COLORS.items():
        normalized_color = tuple(c / 255 for c in color)
        patches.append(
            mpatches.Patch(color=normalized_color, label=CLASS_NAMES[class_id])
        )
    return patches


def visualize_prediction(
    image: np.ndarray,
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    save_path: Optional[Path] = None,
    title: str = ""
):
    """
    Visualize image, ground truth, and prediction side by side.

    Args:
        image: Input image (H, W, C) or (C, H, W)
        ground_truth: Ground truth labels (H, W)
        prediction: Predicted labels (H, W)
        save_path: Path to save figure
        title: Figure title
    """
    if image.ndim == 3 and image.shape[0] in [3, 4]:
        # Convert from (C, H, W) to (H, W, C)
        image = np.transpose(image, (1, 2, 0))

    # Use only RGB bands for display
    if image.shape[2] == 4:
        image_rgb = image[:, :, :3]
    else:
        image_rgb = image

    # Normalize for display
    if image_rgb.max() > 1:
        image_rgb = image_rgb / image_rgb.max()

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # Original image
    axes[0].imshow(image_rgb)
    axes[0].set_title('Input Image')
    axes[0].axis('off')

    # Ground truth
    gt_rgb = colorize_prediction(ground_truth)
    axes[1].imshow(gt_rgb)
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')

    # Prediction
    pred_rgb = colorize_prediction(prediction)
    axes[2].imshow(pred_rgb)
    axes[2].set_title('Prediction')
    axes[2].axis('off')

    # Overlay (prediction on image)
    overlay = image_rgb.copy()
    alpha = 0.5
    pred_rgb_norm = pred_rgb / 255.0
    overlay = overlay * (1 - alpha) + pred_rgb_norm * alpha
    axes[3].imshow(overlay)
    axes[3].set_title('Overlay')
    axes[3].axis('off')

    # Add legend
    legend_patches = create_legend()
    fig.legend(
        handles=legend_patches,
        loc='center right',
        bbox_to_anchor=(1.02, 0.5)
    )

    if title:
        fig.suptitle(title, fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_training_history(
    log_path: Path,
    save_path: Optional[Path] = None
):
    """
    Plot training history from tensorboard logs or CSV.

    Args:
        log_path: Path to training log
        save_path: Path to save figure
    """
    # Try to read from CSV or JSON
    if log_path.suffix == '.json':
        with open(log_path) as f:
            history = json.load(f)
    elif log_path.suffix == '.csv':
        df = pd.read_csv(log_path)
        history = df.to_dict('list')
    else:
        raise ValueError(f"Unsupported log format: {log_path.suffix}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Loss
    if 'train_loss' in history and 'val_loss' in history:
        axes[0, 0].plot(history['train_loss'], label='Train')
        axes[0, 0].plot(history['val_loss'], label='Validation')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Loss Curve')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

    # Accuracy
    if 'train_acc' in history and 'val_acc' in history:
        axes[0, 1].plot(history['train_acc'], label='Train')
        axes[0, 1].plot(history['val_acc'], label='Validation')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Accuracy Curve')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

    # mIoU
    if 'val_miou' in history:
        axes[1, 0].plot(history['val_miou'])
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('mIoU')
        axes[1, 0].set_title('Validation mIoU')
        axes[1, 0].grid(True)

    # Learning rate
    if 'lr' in history:
        axes[1, 1].plot(history['lr'])
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def compare_models(
    results: Dict[str, Dict],
    save_path: Optional[Path] = None
):
    """
    Create comparison plots across multiple models.

    Args:
        results: Dictionary mapping model names to their evaluation results
        save_path: Path to save figure
    """
    model_names = list(results.keys())
    metrics = ['overall_accuracy', 'kappa', 'mean_iou', 'mean_f1', 'mean_boundary_f1']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart of overall metrics
    x = np.arange(len(metrics))
    width = 0.8 / len(model_names)

    for i, model_name in enumerate(model_names):
        values = [results[model_name].get(m, 0) for m in metrics]
        axes[0].bar(x + i * width, values, width, label=model_name)

    axes[0].set_xlabel('Metric')
    axes[0].set_ylabel('Value')
    axes[0].set_title('Model Comparison - Overall Metrics')
    axes[0].set_xticks(x + width * (len(model_names) - 1) / 2)
    axes[0].set_xticklabels(['OA', 'Kappa', 'mIoU', 'mF1', 'mBF1'])
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Per-class IoU comparison
    class_ious = {}
    for model_name in model_names:
        if 'class_ious' in results[model_name]:
            class_ious[model_name] = results[model_name]['class_ious']

    if class_ious:
        class_names = list(list(class_ious.values())[0].keys())
        x = np.arange(len(class_names))
        width = 0.8 / len(model_names)

        for i, model_name in enumerate(model_names):
            values = [class_ious[model_name].get(c, 0) for c in class_names]
            axes[1].bar(x + i * width, values, width, label=model_name)

        axes[1].set_xlabel('Class')
        axes[1].set_ylabel('IoU')
        axes[1].set_title('Model Comparison - Per-class IoU')
        axes[1].set_xticks(x + width * (len(model_names) - 1) / 2)
        axes[1].set_xticklabels(class_names, rotation=45, ha='right')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: List[str],
    save_path: Optional[Path] = None,
    title: str = "Confusion Matrix"
):
    """
    Plot confusion matrix as heatmap.

    Args:
        confusion_matrix: 2D confusion matrix array
        class_names: List of class names
        save_path: Path to save figure
        title: Figure title
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Normalize to percentages
    cm_normalized = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1, keepdims=True)
    cm_normalized = np.nan_to_num(cm_normalized)

    im = ax.imshow(cm_normalized, cmap='Blues')

    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel('Proportion', rotation=-90, va="bottom")

    # Set ticks
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_yticklabels(class_names)

    # Add text annotations
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            text = f'{cm_normalized[i, j]:.2f}\n({confusion_matrix[i, j]})'
            color = 'white' if cm_normalized[i, j] > 0.5 else 'black'
            ax.text(j, i, text, ha='center', va='center', color=color, fontsize=8)

    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def visualize_full_prediction(
    prediction_path: Path,
    save_path: Optional[Path] = None,
    downsample: int = 4
):
    """
    Visualize full-image prediction result.

    Args:
        prediction_path: Path to prediction GeoTIFF
        save_path: Path to save figure
        downsample: Downsample factor for large images
    """
    with rasterio.open(prediction_path) as src:
        prediction = src.read(1)

        if downsample > 1:
            prediction = prediction[::downsample, ::downsample]

    rgb = colorize_prediction(prediction)

    fig, ax = plt.subplots(figsize=(15, 15))
    ax.imshow(rgb)
    ax.axis('off')

    # Add legend
    legend_patches = create_legend()
    ax.legend(
        handles=legend_patches,
        loc='upper right',
        fontsize=12
    )

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def create_ablation_chart(
    results: Dict[str, Dict],
    baseline_name: str = 'exp3_full_resnet50',
    save_path: Optional[Path] = None
):
    """
    Create ablation study visualization.

    Args:
        results: Dictionary of experiment results
        baseline_name: Name of full model experiment
        save_path: Path to save figure
    """
    ablation_experiments = [k for k in results.keys() if 'ablation' in k.lower()]

    if baseline_name not in results:
        print(f"Baseline {baseline_name} not found in results")
        return

    baseline_miou = results[baseline_name]['mean_iou']

    # Calculate performance drop for each ablation
    drops = {}
    for exp in ablation_experiments:
        exp_miou = results[exp]['mean_iou']
        drop = (baseline_miou - exp_miou) / baseline_miou * 100
        drops[exp] = drop

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    exp_names = list(drops.keys())
    drop_values = list(drops.values())

    colors = ['red' if d > 0 else 'green' for d in drop_values]
    bars = ax.bar(range(len(exp_names)), drop_values, color=colors, alpha=0.7)

    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel('Ablation Experiment')
    ax.set_ylabel('mIoU Drop (%)')
    ax.set_title('Ablation Study - Component Contribution')
    ax.set_xticks(range(len(exp_names)))
    ax.set_xticklabels([e.replace('ablation_', '').replace('_', '\n') for e in exp_names])
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar, val in zip(bars, drop_values):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f'{val:.2f}%',
            ha='center',
            va='bottom' if height >= 0 else 'top'
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


if __name__ == "__main__":
    # Test visualization functions
    print("Visualization module loaded successfully")

    # Test colorization
    test_pred = np.random.randint(0, 5, (100, 100))
    rgb = colorize_prediction(test_pred)
    print(f"Colorized prediction shape: {rgb.shape}")

    # Show legend
    plt.figure(figsize=(6, 4))
    patches = create_legend()
    plt.legend(handles=patches, loc='center')
    plt.axis('off')
    plt.title('Class Legend')
    plt.tight_layout()
    plt.savefig('/home/siton01/md0/crf/tcl/results/visualization/class_legend.png', dpi=100)
    plt.close()
    print("Saved class legend to results/visualization/class_legend.png")
