"""
Evaluation module for semantic segmentation
Computes comprehensive metrics including boundary F1
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json
from scipy import ndimage
from sklearn.metrics import confusion_matrix, cohen_kappa_score
import pandas as pd


class SegmentationMetrics:
    """
    Comprehensive metrics calculator for semantic segmentation.

    Metrics computed:
    - Overall Accuracy (OA)
    - Kappa Coefficient
    - Per-class Precision, Recall, F1
    - Per-class IoU (Intersection over Union)
    - Mean IoU (mIoU)
    - Boundary F1 Score
    """

    def __init__(
        self,
        num_classes: int,
        class_names: Optional[List[str]] = None,
        ignore_index: int = -1,
        boundary_threshold: int = 3
    ):
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.ignore_index = ignore_index
        self.boundary_threshold = boundary_threshold

        self.reset()

    def reset(self):
        """Reset all accumulated statistics"""
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.boundary_tp = np.zeros(self.num_classes)
        self.boundary_fp = np.zeros(self.num_classes)
        self.boundary_fn = np.zeros(self.num_classes)

    def update(self, pred: np.ndarray, target: np.ndarray):
        """
        Update metrics with a batch of predictions and targets.

        Args:
            pred: Predicted class labels (B, H, W) or (H, W)
            target: Ground truth labels (B, H, W) or (H, W)
        """
        if pred.ndim == 2:
            pred = pred[np.newaxis, ...]
            target = target[np.newaxis, ...]

        for p, t in zip(pred, target):
            # Mask out ignore index
            if self.ignore_index >= 0:
                valid_mask = t != self.ignore_index
                p = p[valid_mask]
                t = t[valid_mask]
            else:
                p = p.flatten()
                t = t.flatten()

            # Update confusion matrix
            cm = confusion_matrix(t, p, labels=range(self.num_classes))
            self.confusion_matrix += cm

        # Update boundary metrics
        self._update_boundary_metrics(pred, target)

    def _update_boundary_metrics(self, pred: np.ndarray, target: np.ndarray):
        """Update boundary F1 metrics"""
        for p, t in zip(pred, target):
            # Extract boundaries
            pred_boundary = self._extract_boundary(p)
            target_boundary = self._extract_boundary(t)

            # Compute boundary metrics per class
            for c in range(self.num_classes):
                pred_c = (p == c) & pred_boundary
                target_c = (t == c) & target_boundary

                # Dilate for tolerance matching
                if self.boundary_threshold > 1:
                    struct = ndimage.generate_binary_structure(2, 1)
                    target_c_dilated = ndimage.binary_dilation(
                        target_c, struct, iterations=self.boundary_threshold
                    )
                    pred_c_dilated = ndimage.binary_dilation(
                        pred_c, struct, iterations=self.boundary_threshold
                    )
                else:
                    target_c_dilated = target_c
                    pred_c_dilated = pred_c

                # TP, FP, FN
                tp = (pred_c & target_c_dilated).sum()
                fp = (pred_c & ~target_c_dilated).sum()
                fn = (target_c & ~pred_c_dilated).sum()

                self.boundary_tp[c] += tp
                self.boundary_fp[c] += fp
                self.boundary_fn[c] += fn

    def _extract_boundary(self, mask: np.ndarray) -> np.ndarray:
        """Extract boundary pixels from segmentation mask"""
        # Sobel gradient
        gx = ndimage.sobel(mask.astype(float), axis=1)
        gy = ndimage.sobel(mask.astype(float), axis=0)
        boundary = np.sqrt(gx**2 + gy**2) > 0
        return boundary

    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics from accumulated statistics.

        Returns:
            Dictionary with all computed metrics
        """
        results = {}
        cm = self.confusion_matrix

        # Overall Accuracy
        total_correct = np.diag(cm).sum()
        total_pixels = cm.sum()
        results['overall_accuracy'] = total_correct / (total_pixels + 1e-10)

        # Kappa Coefficient
        p0 = results['overall_accuracy']
        pe = (cm.sum(axis=0) * cm.sum(axis=1)).sum() / (total_pixels ** 2 + 1e-10)
        results['kappa'] = (p0 - pe) / (1 - pe + 1e-10)

        # Per-class metrics
        class_metrics = {}
        ious = []
        precisions = []
        recalls = []
        f1s = []

        for c in range(self.num_classes):
            tp = cm[c, c]
            fp = cm[:, c].sum() - tp
            fn = cm[c, :].sum() - tp

            # Precision
            precision = tp / (tp + fp + 1e-10)
            precisions.append(precision)

            # Recall (Producer's Accuracy)
            recall = tp / (tp + fn + 1e-10)
            recalls.append(recall)

            # F1 Score
            f1 = 2 * precision * recall / (precision + recall + 1e-10)
            f1s.append(f1)

            # IoU
            iou = tp / (tp + fp + fn + 1e-10)
            ious.append(iou)

            # User's Accuracy
            user_acc = tp / (cm[:, c].sum() + 1e-10)

            class_metrics[self.class_names[c]] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'iou': iou,
                'producer_accuracy': recall,
                'user_accuracy': user_acc
            }

        results['class_metrics'] = class_metrics
        results['mean_precision'] = np.mean(precisions)
        results['mean_recall'] = np.mean(recalls)
        results['mean_f1'] = np.mean(f1s)
        results['mean_iou'] = np.mean(ious)
        results['class_ious'] = {self.class_names[i]: ious[i] for i in range(self.num_classes)}

        # Boundary F1
        boundary_f1s = []
        for c in range(self.num_classes):
            tp = self.boundary_tp[c]
            fp = self.boundary_fp[c]
            fn = self.boundary_fn[c]

            precision = tp / (tp + fp + 1e-10)
            recall = tp / (tp + fn + 1e-10)
            f1 = 2 * precision * recall / (precision + recall + 1e-10)
            boundary_f1s.append(f1)

        results['boundary_f1'] = {
            self.class_names[i]: boundary_f1s[i] for i in range(self.num_classes)
        }
        results['mean_boundary_f1'] = np.mean(boundary_f1s)

        # Confusion matrix
        results['confusion_matrix'] = cm.tolist()

        return results


def evaluate_model(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    num_classes: int = 5,
    class_names: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Evaluate model on a dataset.

    Args:
        model: PyTorch model
        dataloader: DataLoader for evaluation
        device: Device to run on
        num_classes: Number of classes
        class_names: Optional class names

    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    metrics = SegmentationMetrics(num_classes, class_names)

    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            targets = batch['mask'].numpy()

            outputs = model(images)
            if isinstance(outputs, dict):
                outputs = outputs['segmentation']

            preds = outputs.argmax(dim=1).cpu().numpy()
            metrics.update(preds, targets)

    return metrics.compute()


def generate_report(
    results: Dict[str, float],
    output_path: Path,
    experiment_name: str
):
    """
    Generate comprehensive evaluation report.

    Args:
        results: Dictionary of evaluation results
        output_path: Path to save report
        experiment_name: Name of experiment
    """
    output_path.mkdir(parents=True, exist_ok=True)

    # Save JSON results
    json_path = output_path / f"{experiment_name}_results.json"
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Generate summary table
    summary = {
        'Metric': ['Overall Accuracy', 'Kappa', 'Mean IoU', 'Mean F1', 'Mean Boundary F1'],
        'Value': [
            f"{results['overall_accuracy']:.4f}",
            f"{results['kappa']:.4f}",
            f"{results['mean_iou']:.4f}",
            f"{results['mean_f1']:.4f}",
            f"{results['mean_boundary_f1']:.4f}"
        ]
    }
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(output_path / f"{experiment_name}_summary.csv", index=False)

    # Per-class metrics table
    class_data = []
    for class_name, metrics in results['class_metrics'].items():
        class_data.append({
            'Class': class_name,
            'Precision': f"{metrics['precision']:.4f}",
            'Recall': f"{metrics['recall']:.4f}",
            'F1': f"{metrics['f1']:.4f}",
            'IoU': f"{metrics['iou']:.4f}",
            "Producer's Acc": f"{metrics['producer_accuracy']:.4f}",
            "User's Acc": f"{metrics['user_accuracy']:.4f}"
        })
    class_df = pd.DataFrame(class_data)
    class_df.to_csv(output_path / f"{experiment_name}_per_class.csv", index=False)

    # Confusion matrix
    cm = np.array(results['confusion_matrix'])
    cm_df = pd.DataFrame(
        cm,
        index=[f"True_{name}" for name in results['class_metrics'].keys()],
        columns=[f"Pred_{name}" for name in results['class_metrics'].keys()]
    )
    cm_df.to_csv(output_path / f"{experiment_name}_confusion_matrix.csv")

    print(f"Report saved to {output_path}")
    print("\n" + "=" * 50)
    print(f"Evaluation Results: {experiment_name}")
    print("=" * 50)
    print(summary_df.to_string(index=False))
    print("\nPer-class metrics:")
    print(class_df.to_string(index=False))


def compare_experiments(
    results_dict: Dict[str, Dict],
    output_path: Path
):
    """
    Compare results across multiple experiments.

    Args:
        results_dict: Dictionary mapping experiment names to their results
        output_path: Path to save comparison
    """
    comparison_data = []

    for exp_name, results in results_dict.items():
        row = {
            'Experiment': exp_name,
            'OA': results['overall_accuracy'],
            'Kappa': results['kappa'],
            'mIoU': results['mean_iou'],
            'mF1': results['mean_f1'],
            'mBF1': results['mean_boundary_f1']
        }

        # Add per-class IoU
        for class_name, iou in results['class_ious'].items():
            row[f'IoU_{class_name}'] = iou

        comparison_data.append(row)

    df = pd.DataFrame(comparison_data)
    df = df.sort_values('mIoU', ascending=False)
    df.to_csv(output_path / 'experiment_comparison.csv', index=False)

    print("\nExperiment Comparison:")
    print(df.to_string(index=False))

    return df


if __name__ == "__main__":
    # Test metrics calculation
    np.random.seed(42)

    # Simulate predictions and targets
    pred = np.random.randint(0, 5, (10, 256, 256))
    target = np.random.randint(0, 5, (10, 256, 256))

    # Make predictions somewhat correlated with targets
    pred = np.where(np.random.random((10, 256, 256)) < 0.7, target, pred)

    class_names = ['Background', 'Building', 'Road', 'Parking_Lot', 'Plaza']
    metrics = SegmentationMetrics(5, class_names)
    metrics.update(pred, target)

    results = metrics.compute()

    print("Test Evaluation Results:")
    print(f"  Overall Accuracy: {results['overall_accuracy']:.4f}")
    print(f"  Kappa: {results['kappa']:.4f}")
    print(f"  Mean IoU: {results['mean_iou']:.4f}")
    print(f"  Mean F1: {results['mean_f1']:.4f}")
    print(f"  Mean Boundary F1: {results['mean_boundary_f1']:.4f}")

    print("\nPer-class IoU:")
    for name, iou in results['class_ious'].items():
        print(f"  {name}: {iou:.4f}")
