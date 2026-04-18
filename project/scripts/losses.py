"""
Loss functions for semantic segmentation
Including boundary-aware and multi-scale losses
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List
import numpy as np


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation.
    Handles class imbalance better than cross-entropy.
    """

    def __init__(self, smooth: float = 1.0, ignore_index: int = -1):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predictions (B, C, H, W)
            target: Ground truth (B, H, W)
        """
        num_classes = pred.shape[1]
        pred = F.softmax(pred, dim=1)

        # Create one-hot encoding
        target_one_hot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()

        # Mask out ignore index
        if self.ignore_index >= 0:
            mask = (target != self.ignore_index).unsqueeze(1).float()
            pred = pred * mask
            target_one_hot = target_one_hot * mask

        # Compute dice loss for each class
        dims = (0, 2, 3)
        intersection = (pred * target_one_hot).sum(dims)
        cardinality = (pred + target_one_hot).sum(dims)

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    Ref: Lin et al., "Focal Loss for Dense Object Detection"
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        ignore_index: int = -1
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ignore_index = ignore_index

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(pred, target, reduction='none', ignore_index=self.ignore_index)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            alpha = self.alpha.to(pred.device)
            alpha_t = alpha[target]
            focal_loss = alpha_t * focal_loss

        return focal_loss.mean()


class BoundaryLoss(nn.Module):
    """
    Boundary-aware loss for improving edge detection.
    Computes loss specifically on boundary regions.
    """

    def __init__(self, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.kernel_size = kernel_size

        # Laplacian kernel for edge detection
        kernel = torch.tensor([
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.register_buffer('laplacian', kernel)

    def get_boundary_mask(self, target: torch.Tensor) -> torch.Tensor:
        """Extract boundary regions from segmentation mask"""
        # Convert to float and add channel dim
        target_float = target.unsqueeze(1).float()

        # Ensure laplacian is on the same device and dtype
        laplacian = self.laplacian.to(device=target.device, dtype=target_float.dtype)

        # Apply Laplacian
        boundary = F.conv2d(target_float, laplacian, padding=1)
        boundary = (boundary.abs() > 0).float()

        # Dilate boundary
        boundary = F.max_pool2d(boundary, kernel_size=3, stride=1, padding=1)

        return boundary.squeeze(1)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        boundary_pred: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Get boundary mask from ground truth
        boundary_mask = self.get_boundary_mask(target)

        # Compute cross-entropy loss on boundary regions
        ce_loss = F.cross_entropy(pred, target, reduction='none')

        # Weight by boundary mask
        boundary_loss = (ce_loss * boundary_mask).sum() / (boundary_mask.sum() + 1e-6)

        # If boundary prediction is available, add BCE loss
        # 使用 binary_cross_entropy_with_logits 以兼容 autocast 混合精度训练
        # 注意：boundary_pred 应该是 logits（未经过 sigmoid）
        if boundary_pred is not None:
            boundary_pred_squeezed = boundary_pred.squeeze(1)
            bce_loss = F.binary_cross_entropy_with_logits(
                boundary_pred_squeezed,
                boundary_mask,
                reduction='mean'
            )
            boundary_loss = boundary_loss + bce_loss

        return boundary_loss


class LovaszSoftmaxLoss(nn.Module):
    """
    Lovasz-Softmax loss for IoU optimization.
    Better for optimizing IoU metric directly.
    """

    def __init__(self, ignore_index: int = -1):
        super().__init__()
        self.ignore_index = ignore_index

    def lovasz_grad(self, gt_sorted: torch.Tensor) -> torch.Tensor:
        """Compute gradient of Lovasz extension"""
        gts = gt_sorted.sum()
        intersection = gts - gt_sorted.float().cumsum(0)
        union = gts + (1 - gt_sorted).float().cumsum(0)
        jaccard = 1.0 - intersection / union
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
        return jaccard

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = pred.shape[1]
        pred = F.softmax(pred, dim=1)

        losses = []
        for c in range(num_classes):
            fg = (target == c).float()  # Foreground for class c
            if self.ignore_index >= 0:
                valid = (target != self.ignore_index).float()
                fg = fg * valid

            if fg.sum() == 0:
                continue

            errors = (fg - pred[:, c]).abs()
            errors_sorted, perm = torch.sort(errors.view(-1), descending=True)
            fg_sorted = fg.view(-1)[perm]
            grad = self.lovasz_grad(fg_sorted)
            losses.append(torch.dot(errors_sorted, grad))

        return sum(losses) / len(losses) if losses else torch.tensor(0.0, device=pred.device)


class CombinedLoss(nn.Module):
    """
    Combined loss function with multiple components:
    - Cross-entropy / Focal loss for classification
    - Dice loss for overlap
    - Boundary loss for edge accuracy
    """

    def __init__(
        self,
        num_classes: int = 5,
        class_weights: Optional[List[float]] = None,
        use_focal: bool = True,
        focal_gamma: float = 2.0,
        use_dice: bool = True,
        use_boundary: bool = True,
        boundary_weight: float = 0.5,
        dice_weight: float = 0.5,
        ignore_index: int = -1
    ):
        super().__init__()
        self.use_focal = use_focal
        self.use_dice = use_dice
        self.use_boundary = use_boundary
        self.boundary_weight = boundary_weight
        self.dice_weight = dice_weight

        # Class weights
        if class_weights is not None:
            weight = torch.tensor(class_weights, dtype=torch.float32)
        else:
            weight = None

        # Loss components
        if use_focal:
            self.ce_loss = FocalLoss(gamma=focal_gamma, alpha=weight, ignore_index=ignore_index)
        else:
            self.ce_loss = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index)

        if use_dice:
            self.dice_loss = DiceLoss(ignore_index=ignore_index)

        if use_boundary:
            self.boundary_loss = BoundaryLoss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        boundary_pred: Optional[torch.Tensor] = None
    ) -> dict:
        """
        Compute combined loss.

        Returns:
            Dictionary with 'total' loss and individual components
        """
        losses = {}

        # Cross-entropy / Focal loss
        ce = self.ce_loss(pred, target)
        losses['ce'] = ce
        total = ce

        # Dice loss
        if self.use_dice:
            dice = self.dice_loss(pred, target)
            losses['dice'] = dice
            total = total + self.dice_weight * dice

        # Boundary loss
        if self.use_boundary:
            boundary = self.boundary_loss(pred, target, boundary_pred)
            losses['boundary'] = boundary
            total = total + self.boundary_weight * boundary

        losses['total'] = total
        return losses


class OHEMLoss(nn.Module):
    """
    Online Hard Example Mining loss.
    Focuses on hard-to-classify pixels.
    """

    def __init__(
        self,
        num_classes: int,
        thresh: float = 0.7,
        min_kept: int = 100000,
        ignore_index: int = -1
    ):
        super().__init__()
        self.thresh = thresh
        self.min_kept = min_kept
        self.ignore_index = ignore_index
        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction='none')

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Compute per-pixel loss
        pixel_losses = self.criterion(pred, target).view(-1)

        # Get valid pixels
        if self.ignore_index >= 0:
            valid_mask = (target != self.ignore_index).view(-1)
            pixel_losses = pixel_losses[valid_mask]

        # Sort losses
        sorted_losses, _ = torch.sort(pixel_losses, descending=True)

        # Find threshold
        if sorted_losses.numel() > self.min_kept:
            # Use percentile threshold
            n_kept = max(self.min_kept, int(sorted_losses.numel() * (1 - self.thresh)))
            threshold = sorted_losses[n_kept - 1]

            # Keep hard examples
            hard_mask = pixel_losses > threshold
            if hard_mask.sum() < self.min_kept:
                hard_mask = torch.ones_like(hard_mask, dtype=torch.bool)
                hard_mask[self.min_kept:] = False

            return pixel_losses[hard_mask].mean()
        else:
            return pixel_losses.mean()


def get_loss_function(
    loss_type: str,
    num_classes: int = 5,
    class_weights: Optional[List[float]] = None,
    use_boundary: bool = True,
    boundary_weight: float = 0.5,
    **kwargs
) -> nn.Module:
    """
    Factory function for loss functions.

    Args:
        loss_type: Type of loss ('ce', 'focal', 'dice', 'combined', 'lovasz', 'ohem')
        num_classes: Number of classes
        class_weights: Optional class weights for imbalanced data
        use_boundary: Whether to include boundary loss
        boundary_weight: Weight for boundary loss component
    """
    if loss_type == 'ce':
        weight = torch.tensor(class_weights) if class_weights else None
        return nn.CrossEntropyLoss(weight=weight)
    elif loss_type == 'focal':
        alpha = torch.tensor(class_weights) if class_weights else None
        return FocalLoss(gamma=kwargs.get('focal_gamma', 2.0), alpha=alpha)
    elif loss_type == 'dice':
        return DiceLoss()
    elif loss_type == 'lovasz':
        return LovaszSoftmaxLoss()
    elif loss_type == 'ohem':
        return OHEMLoss(num_classes)
    elif loss_type == 'combined':
        return CombinedLoss(
            num_classes=num_classes,
            class_weights=class_weights,
            use_focal=kwargs.get('use_focal', True),
            focal_gamma=kwargs.get('focal_gamma', 2.0),
            use_dice=True,
            use_boundary=use_boundary,
            boundary_weight=boundary_weight
        )
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


if __name__ == "__main__":
    # Test losses
    pred = torch.randn(2, 5, 64, 64)
    target = torch.randint(0, 5, (2, 64, 64))

    print("Testing loss functions:")

    # Dice loss
    dice = DiceLoss()
    print(f"  Dice loss: {dice(pred, target):.4f}")

    # Focal loss
    focal = FocalLoss()
    print(f"  Focal loss: {focal(pred, target):.4f}")

    # Boundary loss
    boundary = BoundaryLoss()
    print(f"  Boundary loss: {boundary(pred, target):.4f}")

    # Combined loss
    combined = CombinedLoss()
    losses = combined(pred, target)
    print(f"  Combined loss: {losses['total']:.4f}")
    print(f"    - CE: {losses['ce']:.4f}")
    print(f"    - Dice: {losses['dice']:.4f}")
    print(f"    - Boundary: {losses['boundary']:.4f}")
