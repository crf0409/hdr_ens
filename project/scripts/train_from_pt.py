#!/usr/bin/env python
"""
从.pt格式数据训练模型
数据直接从.pt文件加载到GPU，加速训练
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, List
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# TensorBoard is optional
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    SummaryWriter = None

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'project' / 'scripts'))

from config import get_config
from models import (
    UNet, DeepLabV3Plus, MultiScaleFusionNet, FCN, PSPNet, SegNet, HRNetSeg, EfficientUNet,
    MultiScaleFusionNetECA, MultiScaleFusionNetDCN, MultiScaleFusionNetGC, MultiScaleFusionNetStripPSA
)
from losses import CombinedLoss, get_loss_function


class PTDataset(Dataset):
    """
    从.pt文件加载数据的Dataset
    支持预加载到GPU以加速训练
    """

    def __init__(
        self,
        data_dir: Path,
        indices: Optional[List[int]] = None,
        augment: bool = False,
        preload_to_gpu: bool = False,
        device: torch.device = None
    ):
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.preload_to_gpu = preload_to_gpu
        self.device = device

        # 加载元数据
        with open(self.data_dir / 'metadata.json') as f:
            self.metadata = json.load(f)

        self.batch_size = self.metadata['batch_size']
        self.num_batches = self.metadata['num_batches']
        total_samples = self.metadata['stats'].get('total', self.metadata['stats'].get('valid_tiles', 0))

        # 使用指定的索引或全部数据
        if indices is not None:
            self.indices = indices
        else:
            self.indices = list(range(total_samples))

        # 如果预加载到GPU，一次性加载所有数据
        if preload_to_gpu and device is not None:
            print(f"预加载数据到 {device}...")
            self._preload_data()
        else:
            self._cached_batch_idx = -1
            self._cached_data = None
            self._preloaded = False

    def _preload_data(self):
        """预加载所有数据到GPU"""
        all_images = []
        all_masks = []

        for batch_idx in tqdm(range(self.num_batches), desc="加载数据"):
            batch_file = self.data_dir / f'batch_{batch_idx:04d}.pt'
            batch_data = torch.load(batch_file)
            all_images.append(batch_data['images'])
            if batch_data['masks'] is not None:
                all_masks.append(batch_data['masks'])

        self._all_images = torch.cat(all_images, dim=0).to(self.device)
        if all_masks:
            self._all_masks = torch.cat(all_masks, dim=0).to(self.device)
        else:
            self._all_masks = None

        self._preloaded = True
        print(f"数据已加载到GPU: {self._all_images.shape}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]

        if hasattr(self, '_preloaded') and self._preloaded:
            # 从预加载的数据获取
            image = self._all_images[real_idx]
            mask = self._all_masks[real_idx] if self._all_masks is not None else None
        else:
            # 按需加载
            batch_idx = real_idx // self.batch_size
            local_idx = real_idx % self.batch_size

            if batch_idx != self._cached_batch_idx:
                batch_file = self.data_dir / f'batch_{batch_idx:04d}.pt'
                self._cached_data = torch.load(batch_file)
                self._cached_batch_idx = batch_idx

            image = self._cached_data['images'][local_idx]
            mask = self._cached_data['masks'][local_idx] if self._cached_data['masks'] is not None else None

        # 归一化：遥感影像像素值范围约0-15000，除以10000缩放到0-1.5
        image = image.float() / 10000.0

        # 数据增强
        if self.augment:
            image, mask = self._apply_augmentation(image, mask)

        if mask is None:
            mask = torch.zeros(image.shape[1:], dtype=torch.long)

        return {'image': image, 'mask': mask}

    def _apply_augmentation(self, image: torch.Tensor, mask: torch.Tensor):
        """简单的数据增强（在GPU上执行）"""
        # 随机水平翻转
        if torch.rand(1).item() > 0.5:
            image = torch.flip(image, dims=[2])
            if mask is not None:
                mask = torch.flip(mask, dims=[1])

        # 随机垂直翻转
        if torch.rand(1).item() > 0.5:
            image = torch.flip(image, dims=[1])
            if mask is not None:
                mask = torch.flip(mask, dims=[0])

        # 随机旋转90度
        k = torch.randint(0, 4, (1,)).item()
        if k > 0:
            image = torch.rot90(image, k, dims=[1, 2])
            if mask is not None:
                mask = torch.rot90(mask, k, dims=[0, 1])

        return image, mask


class Trainer:
    """训练器类"""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        scheduler,
        config: dict,
        device: torch.device,
        experiment_name: str,
        output_dir: Path
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = device
        self.experiment_name = experiment_name
        self.output_dir = output_dir

        # 混合精度训练
        self.scaler = GradScaler() if config.get('use_amp', True) else None

        # TensorBoard (optional)
        if HAS_TENSORBOARD:
            self.writer = SummaryWriter(output_dir / 'tensorboard' / experiment_name)
        else:
            self.writer = None

        # 最佳模型跟踪
        self.best_val_loss = float('inf')
        self.best_val_iou = 0.0
        self.patience_counter = 0

        # 设置日志
        self._setup_logging()

    def _setup_logging(self):
        log_dir = self.output_dir / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"{self.experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)

            self.optimizer.zero_grad()

            # 混合精度前向传播
            if self.scaler is not None:
                with autocast():
                    outputs = self.model(images)
                    if isinstance(outputs, dict):
                        pred = outputs['segmentation']
                        boundary_pred = outputs.get('boundary')
                    else:
                        pred = outputs
                        boundary_pred = None

                    if isinstance(self.criterion, CombinedLoss):
                        losses = self.criterion(pred, masks, boundary_pred)
                        loss = losses['total']
                    else:
                        loss = self.criterion(pred, masks)

                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                if isinstance(outputs, dict):
                    pred = outputs['segmentation']
                else:
                    pred = outputs

                loss = self.criterion(pred, masks)
                if isinstance(loss, dict):
                    loss = loss['total']

                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        return {'avg_loss': total_loss / num_batches}

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """验证模型"""
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_pixels = 0

        # IoU计算
        intersection = torch.zeros(5, device=self.device)
        union = torch.zeros(5, device=self.device)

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

            # 计算精度
            pred_classes = pred.argmax(dim=1)
            total_correct += (pred_classes == masks).sum().item()
            total_pixels += masks.numel()

            # 计算IoU
            for c in range(5):
                pred_c = pred_classes == c
                target_c = masks == c
                intersection[c] += (pred_c & target_c).sum()
                union[c] += (pred_c | target_c).sum()

        # 计算指标
        oa = total_correct / total_pixels
        iou = intersection / (union + 1e-6)
        miou = iou.mean().item()

        return {
            'avg_loss': total_loss / len(self.val_loader),
            'overall_accuracy': oa,
            'mean_iou': miou,
            'class_iou': iou.cpu().tolist()
        }

    def train(self, num_epochs: int, patience: int = 20):
        """主训练循环"""
        self.logger.info(f"开始训练: {self.experiment_name}")
        self.logger.info(f"设备: {self.device}")
        self.logger.info(f"训练轮次: {num_epochs}")

        for epoch in range(1, num_epochs + 1):
            # 训练
            train_metrics = self.train_epoch(epoch)
            self.logger.info(f"Epoch {epoch} - 训练损失: {train_metrics['avg_loss']:.4f}")

            # 验证
            val_metrics = self.validate(epoch)
            self.logger.info(
                f"Epoch {epoch} - 验证损失: {val_metrics['avg_loss']:.4f}, "
                f"OA: {val_metrics['overall_accuracy']:.4f}, "
                f"mIoU: {val_metrics['mean_iou']:.4f}"
            )

            # TensorBoard记录 (if available)
            if self.writer is not None:
                self.writer.add_scalar('Loss/train', train_metrics['avg_loss'], epoch)
                self.writer.add_scalar('Loss/val', val_metrics['avg_loss'], epoch)
                self.writer.add_scalar('Metrics/OA', val_metrics['overall_accuracy'], epoch)
                self.writer.add_scalar('Metrics/mIoU', val_metrics['mean_iou'], epoch)

            # 学习率调度
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['avg_loss'])
                else:
                    self.scheduler.step()

            # 保存最佳模型
            if val_metrics['mean_iou'] > self.best_val_iou:
                self.best_val_iou = val_metrics['mean_iou']
                self.best_val_loss = val_metrics['avg_loss']
                self._save_checkpoint(epoch, is_best=True)
                self.patience_counter = 0
                self.logger.info(f"保存最佳模型! mIoU: {self.best_val_iou:.4f}")
            else:
                self.patience_counter += 1

            # 早停
            if self.patience_counter >= patience:
                self.logger.info(f"早停于 epoch {epoch}")
                break

            # 定期保存
            if epoch % 10 == 0:
                self._save_checkpoint(epoch, is_best=False)

        if self.writer is not None:
            self.writer.close()
        self.logger.info(f"训练完成. 最佳mIoU: {self.best_val_iou:.4f}")

    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """保存检查点"""
        checkpoint_dir = self.output_dir / 'checkpoints'
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_iou': self.best_val_iou,
            'best_val_loss': self.best_val_loss
        }

        if is_best:
            path = checkpoint_dir / f'{self.experiment_name}_best.pth'
        else:
            path = checkpoint_dir / f'{self.experiment_name}_epoch{epoch}.pth'

        torch.save(checkpoint, path)


def get_model(model_name: str, config: dict, num_classes: int = 5):
    """创建模型"""
    backbone = config.get('backbone', 'resnet50')
    use_attention = config.get('use_attention', True)

    if model_name == 'unet':
        return UNet(
            in_channels=4,
            num_classes=num_classes,
            backbone=backbone,
            pretrained=True,
            use_attention=use_attention
        )
    elif model_name == 'deeplabv3plus':
        return DeepLabV3Plus(
            in_channels=4,
            num_classes=num_classes,
            backbone=backbone,
            pretrained=True,
            use_attention=use_attention
        )
    elif model_name == 'multiscale_fusion':
        return MultiScaleFusionNet(
            in_channels=4,
            num_classes=num_classes,
            backbone=backbone,
            pretrained=True,
            use_multiscale_input=config.get('use_multiscale_input', False),
            use_feature_pyramid=config.get('use_feature_pyramid', True),
            use_attention=use_attention,
            use_boundary_refinement=config.get('use_boundary_loss', True)
        )
    # ========== Innovative variant models ==========
    elif model_name == 'multiscale_fusion_eca':
        return MultiScaleFusionNetECA(
            in_channels=4,
            num_classes=num_classes,
            backbone=backbone,
            pretrained=True,
            use_multiscale_input=config.get('use_multiscale_input', False),
            use_feature_pyramid=config.get('use_feature_pyramid', True),
            use_boundary_refinement=config.get('use_boundary_loss', True)
        )
    elif model_name == 'multiscale_fusion_dcn':
        return MultiScaleFusionNetDCN(
            in_channels=4,
            num_classes=num_classes,
            backbone=backbone,
            pretrained=True,
            use_multiscale_input=config.get('use_multiscale_input', False),
            use_feature_pyramid=config.get('use_feature_pyramid', True),
            use_boundary_refinement=config.get('use_boundary_loss', True)
        )
    elif model_name == 'multiscale_fusion_gc':
        return MultiScaleFusionNetGC(
            in_channels=4,
            num_classes=num_classes,
            backbone=backbone,
            pretrained=True,
            use_multiscale_input=config.get('use_multiscale_input', False),
            use_feature_pyramid=config.get('use_feature_pyramid', True),
            use_boundary_refinement=config.get('use_boundary_loss', True)
        )
    elif model_name == 'multiscale_fusion_strip_psa':
        return MultiScaleFusionNetStripPSA(
            in_channels=4,
            num_classes=num_classes,
            backbone=backbone,
            pretrained=True,
            use_multiscale_input=config.get('use_multiscale_input', False),
            use_feature_pyramid=config.get('use_feature_pyramid', True),
            use_boundary_refinement=config.get('use_boundary_loss', True)
        )
    # ========== Baseline models ==========
    elif model_name == 'fcn':
        return FCN(
            in_channels=4,
            num_classes=num_classes,
            backbone=backbone,
            pretrained=True
        )
    elif model_name == 'pspnet':
        return PSPNet(
            in_channels=4,
            num_classes=num_classes,
            backbone=backbone,
            pretrained=True
        )
    elif model_name == 'segnet':
        return SegNet(
            in_channels=4,
            num_classes=num_classes,
            backbone=backbone,
            pretrained=True
        )
    elif model_name == 'hrnet':
        return HRNetSeg(
            in_channels=4,
            num_classes=num_classes,
            base_channels=config.get('hrnet_channels', 48),
            pretrained=True
        )
    elif model_name == 'efficientunet':
        return EfficientUNet(
            in_channels=4,
            num_classes=num_classes,
            pretrained=True
        )
    else:
        raise ValueError(f"未知模型: {model_name}")


def main():
    parser = argparse.ArgumentParser(description='从.pt数据训练模型')
    parser.add_argument('--data_dir', type=str, required=True, help='.pt数据目录')
    parser.add_argument('--model', type=str, default='unet',
                        choices=['unet', 'deeplabv3plus', 'multiscale_fusion',
                                 'multiscale_fusion_eca', 'multiscale_fusion_dcn',
                                 'multiscale_fusion_gc', 'multiscale_fusion_strip_psa',
                                 'fcn', 'pspnet', 'segnet', 'hrnet', 'efficientunet'])
    parser.add_argument('--backbone', type=str, default='resnet50',
                        choices=['resnet34', 'resnet50', 'resnet101'])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--preload', action='store_true', help='预加载数据到GPU')
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--experiment', type=str, default='experiment')

    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 数据目录
    data_dir = Path(args.data_dir)

    # 加载数据划分
    splits_file = data_dir / 'splits.json'
    if splits_file.exists():
        with open(splits_file) as f:
            splits = json.load(f)
    else:
        # 创建默认划分
        with open(data_dir / 'metadata.json') as f:
            metadata = json.load(f)
        num_samples = metadata['stats'].get('total', metadata['stats'].get('valid_tiles', 0))
        indices = np.random.permutation(num_samples).tolist()
        n_train = int(num_samples * 0.7)
        n_val = int(num_samples * 0.15)
        splits = {
            'train': indices[:n_train],
            'val': indices[n_train:n_train + n_val],
            'test': indices[n_train + n_val:]
        }

    print(f"训练集: {len(splits['train'])}, 验证集: {len(splits['val'])}")

    # 创建数据集
    train_dataset = PTDataset(
        data_dir,
        indices=splits['train'],
        augment=True,
        preload_to_gpu=args.preload,
        device=device
    )

    val_dataset = PTDataset(
        data_dir,
        indices=splits['val'],
        augment=False,
        preload_to_gpu=args.preload,
        device=device
    )

    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,  # 预加载数据，加速训练
        pin_memory=not args.preload
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,  # 预加载数据，加速训练
        pin_memory=not args.preload
    )

    # 创建模型
    model_config = {
        'backbone': args.backbone,
        'use_attention': True,
        'use_multiscale_input': False,
        'use_feature_pyramid': True,
        'use_boundary_loss': True
    }

    model = get_model(args.model, model_config).to(device)

    # 打印模型参数
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {num_params:,}")

    # 损失函数
    criterion = get_loss_function(
        'combined',
        num_classes=5,
        use_boundary=model_config['use_boundary_loss']
    )

    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # 学习率调度
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # 输出目录
    output_dir = Path(args.output) if args.output else PROJECT_ROOT / 'project' / 'models'
    output_dir.mkdir(parents=True, exist_ok=True)

    # 创建训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config={'use_amp': True},
        device=device,
        experiment_name=args.experiment,
        output_dir=output_dir
    )

    # 训练
    trainer.train(num_epochs=args.epochs)


if __name__ == '__main__':
    main()
