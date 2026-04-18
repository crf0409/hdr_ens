"""
Training script for Impervious Surface Extraction models
Supports multiple model architectures and experiment configurations
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Tuple
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config, TrainingConfig, ModelConfig
from dataset import create_dataloaders, ImperviousSurfaceDataset
from losses import get_loss_function, CombinedLoss
from models import UNet, DeepLabV3Plus, MultiScaleFusionNet
from models.unet import UNetMultiScale
from models.deeplabv3plus import DeepLabV3PlusMultiScale


def setup_logging(log_dir: Path, experiment_name: str) -> logging.Logger:
    """Setup logging configuration"""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def get_model(
    model_name: str,
    config: dict,
    num_classes: int = 5,
    in_channels: int = 4
) -> nn.Module:
    """
    Factory function to create model based on configuration.

    Args:
        model_name: Model type ('unet', 'deeplabv3plus', 'multiscale_fusion')
        config: Model configuration dictionary
        num_classes: Number of output classes
        in_channels: Number of input channels
    """
    model_config = config.get('model', {})
    backbone = model_config.get('backbone', 'resnet50')
    use_attention = model_config.get('use_attention', True)
    attention_type = model_config.get('attention_type', 'se')
    use_multiscale_input = model_config.get('use_multiscale_input', False)

    if model_name == 'unet':
        if use_multiscale_input:
            model = UNetMultiScale(
                in_channels=in_channels,
                num_classes=num_classes,
                backbone=backbone,
                pretrained=True,
                use_attention=use_attention,
                attention_type=attention_type
            )
        else:
            model = UNet(
                in_channels=in_channels,
                num_classes=num_classes,
                backbone=backbone,
                pretrained=True,
                use_attention=use_attention,
                attention_type=attention_type
            )
    elif model_name == 'deeplabv3plus':
        if use_multiscale_input or model_config.get('use_feature_pyramid', False):
            model = DeepLabV3PlusMultiScale(
                in_channels=in_channels,
                num_classes=num_classes,
                backbone=backbone,
                pretrained=True,
                use_attention=use_attention,
                attention_type=attention_type
            )
        else:
            model = DeepLabV3Plus(
                in_channels=in_channels,
                num_classes=num_classes,
                backbone=backbone,
                pretrained=True,
                use_attention=use_attention,
                attention_type=attention_type
            )
    elif model_name == 'multiscale_fusion':
        model = MultiScaleFusionNet(
            in_channels=in_channels,
            num_classes=num_classes,
            backbone=backbone,
            pretrained=True,
            use_multiscale_input=use_multiscale_input,
            use_feature_pyramid=model_config.get('use_feature_pyramid', True),
            use_attention=use_attention,
            attention_type=attention_type,
            use_boundary_refinement=model_config.get('use_boundary_loss', True)
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model


def get_optimizer(model: nn.Module, config: TrainingConfig) -> optim.Optimizer:
    """Create optimizer based on configuration"""
    if config.optimizer == 'adam':
        return optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
    elif config.optimizer == 'adamw':
        return optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
    elif config.optimizer == 'sgd':
        return optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=0.9,
            weight_decay=config.weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}")


def get_scheduler(optimizer: optim.Optimizer, config: TrainingConfig, num_epochs: int):
    """Create learning rate scheduler"""
    if config.scheduler == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs - config.warmup_epochs,
            eta_min=config.min_lr
        )
    elif config.scheduler == 'step':
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=30,
            gamma=0.1
        )
    elif config.scheduler == 'plateau':
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            min_lr=config.min_lr
        )
    else:
        return None


class Trainer:
    """
    Trainer class for model training and validation.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        scheduler,
        config: TrainingConfig,
        device: torch.device,
        experiment_name: str,
        output_dir: Path,
        logger: logging.Logger
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = device
        self.experiment_name = experiment_name
        self.output_dir = output_dir
        self.logger = logger

        # Mixed precision training
        self.scaler = GradScaler() if config.use_amp else None

        # Tensorboard
        self.writer = SummaryWriter(output_dir / 'tensorboard' / experiment_name)

        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_val_iou = 0.0
        self.patience_counter = 0

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        loss_components = {}

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)

            self.optimizer.zero_grad()

            # Forward pass with mixed precision
            if self.config.use_amp:
                with autocast():
                    outputs = self.model(images)
                    if isinstance(outputs, dict):
                        pred = outputs['segmentation']
                        boundary_pred = outputs.get('boundary', None)
                    else:
                        pred = outputs
                        boundary_pred = None

                    if isinstance(self.criterion, CombinedLoss):
                        losses = self.criterion(pred, masks, boundary_pred)
                        loss = losses['total']
                    else:
                        loss = self.criterion(pred, masks)
                        losses = {'total': loss}

                # Backward pass
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                if isinstance(outputs, dict):
                    pred = outputs['segmentation']
                    boundary_pred = outputs.get('boundary', None)
                else:
                    pred = outputs
                    boundary_pred = None

                if isinstance(self.criterion, CombinedLoss):
                    losses = self.criterion(pred, masks, boundary_pred)
                    loss = losses['total']
                else:
                    loss = self.criterion(pred, masks)
                    losses = {'total': loss}

                loss.backward()
                self.optimizer.step()

            # Accumulate losses
            total_loss += loss.item()
            for k, v in losses.items():
                if k not in loss_components:
                    loss_components[k] = 0.0
                loss_components[k] += v.item() if isinstance(v, torch.Tensor) else v

            pbar.set_postfix({'loss': loss.item()})

        # Average losses
        num_batches = len(self.train_loader)
        avg_loss = total_loss / num_batches
        for k in loss_components:
            loss_components[k] /= num_batches

        return {'avg_loss': avg_loss, **loss_components}

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        for batch in tqdm(self.val_loader, desc="Validation"):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)

            outputs = self.model(images)
            if isinstance(outputs, dict):
                pred = outputs['segmentation']
            else:
                pred = outputs

            loss = self.criterion(pred, masks)
            if isinstance(loss, dict):
                loss = loss['total']
            total_loss += loss.item()

            # Collect predictions for metrics
            pred_classes = pred.argmax(dim=1).cpu().numpy()
            all_preds.append(pred_classes)
            all_targets.append(masks.cpu().numpy())

        # Compute metrics
        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)

        metrics = self.compute_metrics(all_preds, all_targets)
        metrics['avg_loss'] = total_loss / len(self.val_loader)

        return metrics

    def compute_metrics(self, preds: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
        """Compute evaluation metrics"""
        num_classes = 5

        # Overall accuracy
        correct = (preds == targets).sum()
        total = targets.size
        oa = correct / total

        # Per-class IoU
        ious = []
        for c in range(num_classes):
            pred_c = preds == c
            target_c = targets == c
            intersection = (pred_c & target_c).sum()
            union = (pred_c | target_c).sum()
            if union > 0:
                ious.append(intersection / union)
            else:
                ious.append(0.0)

        mean_iou = np.mean(ious)

        return {
            'overall_accuracy': oa,
            'mean_iou': mean_iou,
            'class_ious': ious
        }

    def train(self, num_epochs: int):
        """Main training loop"""
        self.logger.info(f"Starting training for {num_epochs} epochs")
        self.logger.info(f"Model: {self.experiment_name}")
        self.logger.info(f"Device: {self.device}")

        for epoch in range(1, num_epochs + 1):
            # Train
            train_metrics = self.train_epoch(epoch)
            self.logger.info(f"Epoch {epoch} - Train Loss: {train_metrics['avg_loss']:.4f}")

            # Validate
            val_metrics = self.validate(epoch)
            self.logger.info(
                f"Epoch {epoch} - Val Loss: {val_metrics['avg_loss']:.4f}, "
                f"OA: {val_metrics['overall_accuracy']:.4f}, "
                f"mIoU: {val_metrics['mean_iou']:.4f}"
            )

            # Log to tensorboard
            self.writer.add_scalar('Loss/train', train_metrics['avg_loss'], epoch)
            self.writer.add_scalar('Loss/val', val_metrics['avg_loss'], epoch)
            self.writer.add_scalar('Metrics/OA', val_metrics['overall_accuracy'], epoch)
            self.writer.add_scalar('Metrics/mIoU', val_metrics['mean_iou'], epoch)

            # Learning rate scheduling
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['avg_loss'])
                else:
                    self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]['lr']
            self.writer.add_scalar('LR', current_lr, epoch)

            # Save best model
            if val_metrics['mean_iou'] > self.best_val_iou:
                self.best_val_iou = val_metrics['mean_iou']
                self.best_val_loss = val_metrics['avg_loss']
                self.save_checkpoint(epoch, is_best=True)
                self.patience_counter = 0
                self.logger.info(f"New best model saved! mIoU: {self.best_val_iou:.4f}")
            else:
                self.patience_counter += 1

            # Early stopping
            if self.patience_counter >= self.config.early_stopping_patience:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break

            # Save periodic checkpoint
            if epoch % 10 == 0:
                self.save_checkpoint(epoch, is_best=False)

        self.writer.close()
        self.logger.info(f"Training completed. Best mIoU: {self.best_val_iou:.4f}")

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint_dir = self.output_dir / 'checkpoints'
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_iou': self.best_val_iou,
            'best_val_loss': self.best_val_loss,
            'config': self.config.__dict__ if hasattr(self.config, '__dict__') else self.config
        }

        if is_best:
            path = checkpoint_dir / f'{self.experiment_name}_best.pth'
        else:
            path = checkpoint_dir / f'{self.experiment_name}_epoch{epoch}.pth'

        torch.save(checkpoint, path)


def main():
    parser = argparse.ArgumentParser(description='Train Impervious Surface Extraction Model')
    parser.add_argument('--experiment', type=str, default='exp3_full_resnet50',
                        help='Experiment name from config')
    parser.add_argument('--model', type=str, default=None,
                        help='Override model type')
    parser.add_argument('--backbone', type=str, default=None,
                        help='Override backbone')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override number of epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override batch size')
    parser.add_argument('--lr', type=float, default=None,
                        help='Override learning rate')
    parser.add_argument('--tile_size', type=int, default=256,
                        help='Input tile size')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    args = parser.parse_args()

    # Load configuration
    config = get_config()

    # Get experiment configuration
    exp_config = config['experiment'].experiments.get(args.experiment, {})

    # Override with command line arguments
    if args.model:
        exp_config['model'] = args.model
    if args.backbone:
        exp_config['backbone'] = args.backbone

    # Merge experiment config into model config
    model_config_dict = {
        'backbone': exp_config.get('backbone', config['model'].backbone),
        'use_attention': exp_config.get('use_attention', config['model'].use_attention),
        'attention_type': config['model'].attention_type,
        'use_multiscale_input': exp_config.get('use_multiscale_input', False),
        'use_feature_pyramid': exp_config.get('use_feature_pyramid', False),
        'use_boundary_loss': exp_config.get('use_boundary_loss', False)
    }

    # Training config overrides
    train_config = config['training']
    if args.epochs:
        train_config.epochs = args.epochs
    if args.batch_size:
        train_config.batch_size = args.batch_size
    if args.lr:
        train_config.learning_rate = args.lr

    # Setup
    output_dir = Path(config['training'].checkpoint_dir).parent
    logger = setup_logging(output_dir / 'logs', args.experiment)

    logger.info(f"Experiment: {args.experiment}")
    logger.info(f"Configuration: {exp_config}")

    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Create dataloaders
    logger.info("Creating dataloaders...")
    try:
        dataloaders = create_dataloaders(
            config,
            tile_size=args.tile_size,
            use_multiscale=model_config_dict['use_multiscale_input']
        )
    except Exception as e:
        logger.warning(f"Could not create dataloaders: {e}")
        logger.info("Please ensure training data is available in dataset/training_data/")
        return

    # Create model
    logger.info("Creating model...")
    model_name = exp_config.get('model', 'unet')
    model = get_model(
        model_name,
        {'model': model_config_dict},
        num_classes=config['classes'].num_classes,
        in_channels=4
    )

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {num_params:,}")

    # Loss function
    loss_config = {
        'loss_type': config['training'].loss_type,
        'num_classes': config['classes'].num_classes,
        'class_weights': config['classes'].class_weights,
        'use_boundary': model_config_dict['use_boundary_loss'],
        'boundary_weight': config['training'].boundary_loss_weight,
        'use_focal': True,
        'focal_gamma': config['training'].focal_gamma
    }
    criterion = get_loss_function(**loss_config)

    # Optimizer and scheduler
    optimizer = get_optimizer(model, train_config)
    scheduler = get_scheduler(optimizer, train_config, train_config.epochs)

    # Resume from checkpoint
    start_epoch = 1
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config=train_config,
        device=device,
        experiment_name=args.experiment,
        output_dir=output_dir,
        logger=logger
    )

    # Train
    trainer.train(train_config.epochs)


if __name__ == '__main__':
    main()
