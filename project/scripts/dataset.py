"""
Dataset module for Impervious Surface Extraction
Handles data loading, preprocessing, and augmentation
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import rasterio
from rasterio.windows import Window
import cv2

from config import DataConfig, ClassConfig, AugmentationConfig, get_config


class ImperviousSurfaceDataset(Dataset):
    """
    PyTorch Dataset for impervious surface segmentation.
    Supports multi-scale tile loading and data augmentation.
    """

    def __init__(
        self,
        image_paths: List[Path],
        mask_paths: List[Path],
        tile_size: int = 256,
        transform: Optional[A.Compose] = None,
        mode: str = "train"
    ):
        """
        Args:
            image_paths: List of paths to image tiles
            mask_paths: List of paths to mask tiles
            tile_size: Size of input tiles
            transform: Albumentations transform pipeline
            mode: 'train', 'val', or 'test'
        """
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.tile_size = tile_size
        self.transform = transform
        self.mode = mode

        assert len(image_paths) == len(mask_paths), \
            f"Mismatch: {len(image_paths)} images vs {len(mask_paths)} masks"

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Load image (4-band GeoTIFF)
        image = self._load_image(self.image_paths[idx])

        # Load mask (single-band classification map)
        mask = self._load_mask(self.mask_paths[idx])

        # Apply augmentation
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        else:
            # Default normalization and tensor conversion
            image = torch.from_numpy(image.transpose(2, 0, 1)).float()
            mask = torch.from_numpy(mask).long()

        return {
            'image': image,
            'mask': mask,
            'path': str(self.image_paths[idx])
        }

    def _load_image(self, path: Path) -> np.ndarray:
        """Load multi-band image"""
        with rasterio.open(path) as src:
            # Read all bands (B, G, R, NIR)
            image = src.read()  # Shape: (C, H, W)
            image = image.transpose(1, 2, 0)  # Shape: (H, W, C)

            # Normalize to 0-1 range (assuming uint16 data)
            if image.dtype == np.uint16:
                image = image.astype(np.float32) / 65535.0
            elif image.dtype == np.uint8:
                image = image.astype(np.float32) / 255.0
            else:
                image = image.astype(np.float32)

        return image

    def _load_mask(self, path: Path) -> np.ndarray:
        """Load classification mask"""
        with rasterio.open(path) as src:
            mask = src.read(1)  # Single band
        return mask.astype(np.int64)


class MultiScaleDataset(Dataset):
    """
    Dataset that provides multi-scale views of the same tile.
    Used for multi-scale input fusion strategy.
    """

    def __init__(
        self,
        image_paths: List[Path],
        mask_paths: List[Path],
        scales: List[int] = [128, 256, 512],
        base_size: int = 256,
        transform: Optional[A.Compose] = None,
        mode: str = "train"
    ):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.scales = scales
        self.base_size = base_size
        self.transform = transform
        self.mode = mode

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Load original image and mask at largest scale
        image = self._load_image(self.image_paths[idx])
        mask = self._load_mask(self.mask_paths[idx])

        # Generate multi-scale inputs
        multi_scale_images = []
        for scale in self.scales:
            if scale != self.base_size:
                # Resize image to target scale
                scaled_image = cv2.resize(
                    image,
                    (scale, scale),
                    interpolation=cv2.INTER_LINEAR
                )
                # Resize back to base size for consistent input
                scaled_image = cv2.resize(
                    scaled_image,
                    (self.base_size, self.base_size),
                    interpolation=cv2.INTER_LINEAR
                )
            else:
                scaled_image = cv2.resize(
                    image,
                    (self.base_size, self.base_size),
                    interpolation=cv2.INTER_LINEAR
                )
            multi_scale_images.append(scaled_image)

        # Resize mask to base size
        mask = cv2.resize(
            mask,
            (self.base_size, self.base_size),
            interpolation=cv2.INTER_NEAREST
        )

        # Apply augmentation to all scales consistently
        if self.transform:
            # Apply same geometric transform to all scales
            seed = np.random.randint(2147483647)
            transformed_images = []
            for i, scaled_img in enumerate(multi_scale_images):
                np.random.seed(seed)
                if i == 0:
                    transformed = self.transform(image=scaled_img, mask=mask)
                    transformed_images.append(transformed['image'])
                    mask = transformed['mask']
                else:
                    transformed = self.transform(image=scaled_img, mask=mask)
                    transformed_images.append(transformed['image'])

            # Stack multi-scale images
            images = torch.stack(transformed_images, dim=0)  # (num_scales, C, H, W)
        else:
            images = torch.stack([
                torch.from_numpy(img.transpose(2, 0, 1)).float()
                for img in multi_scale_images
            ], dim=0)
            mask = torch.from_numpy(mask).long()

        return {
            'images': images,
            'mask': mask,
            'path': str(self.image_paths[idx])
        }

    def _load_image(self, path: Path) -> np.ndarray:
        with rasterio.open(path) as src:
            image = src.read().transpose(1, 2, 0)
            if image.dtype == np.uint16:
                image = image.astype(np.float32) / 65535.0
            elif image.dtype == np.uint8:
                image = image.astype(np.float32) / 255.0
            else:
                image = image.astype(np.float32)
        return image

    def _load_mask(self, path: Path) -> np.ndarray:
        with rasterio.open(path) as src:
            mask = src.read(1)
        return mask.astype(np.int64)


def get_training_augmentation(config: AugmentationConfig, tile_size: int = 256) -> A.Compose:
    """Get training augmentation pipeline"""
    transforms = []

    # Geometric transforms
    if config.random_rotate:
        transforms.append(A.Rotate(limit=config.rotate_limit, p=0.5))

    if config.random_flip:
        transforms.append(A.HorizontalFlip(p=config.horizontal_flip_prob))
        transforms.append(A.VerticalFlip(p=config.vertical_flip_prob))

    if config.random_scale:
        transforms.append(A.RandomScale(
            scale_limit=(config.scale_limit[0] - 1, config.scale_limit[1] - 1),
            p=0.5
        ))

    if config.random_crop:
        transforms.append(A.RandomCrop(height=tile_size, width=tile_size, p=1.0))

    # Color transforms (only for RGB channels)
    if config.color_jitter:
        transforms.append(A.ColorJitter(
            brightness=config.brightness_limit,
            contrast=config.contrast_limit,
            saturation=config.saturation_limit,
            p=0.5
        ))

    # Noise and blur
    if config.gaussian_noise:
        transforms.append(A.GaussNoise(
            var_limit=config.noise_var_limit,
            p=0.3
        ))

    if config.random_blur:
        transforms.append(A.GaussianBlur(blur_limit=config.blur_limit, p=0.2))

    # Normalization and tensor conversion
    transforms.append(A.Normalize(mean=[0.0] * 4, std=[1.0] * 4, max_pixel_value=1.0))
    transforms.append(ToTensorV2())

    return A.Compose(transforms)


def get_validation_augmentation(tile_size: int = 256) -> A.Compose:
    """Get validation/test augmentation pipeline (no augmentation, just normalization)"""
    return A.Compose([
        A.Resize(height=tile_size, width=tile_size),
        A.Normalize(mean=[0.0] * 4, std=[1.0] * 4, max_pixel_value=1.0),
        ToTensorV2()
    ])


def create_data_split(
    dataset_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Dict[str, List[Tuple[Path, Path]]]:
    """
    Create train/val/test split from dataset directory.

    Returns:
        Dictionary with 'train', 'val', 'test' keys containing list of (image, mask) tuples
    """
    np.random.seed(seed)

    images_dir = dataset_dir / "training_data" / "images"
    labels_dir = dataset_dir / "training_data" / "labels"

    # Get all image-mask pairs
    image_files = sorted(list(images_dir.glob("*.tif")))
    pairs = []
    for img_path in image_files:
        mask_path = labels_dir / img_path.name
        if mask_path.exists():
            pairs.append((img_path, mask_path))

    # Shuffle and split
    np.random.shuffle(pairs)
    n_total = len(pairs)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    split = {
        'train': pairs[:n_train],
        'val': pairs[n_train:n_train + n_val],
        'test': pairs[n_train + n_val:]
    }

    # Save split info
    split_info = {
        'train': [str(p[0]) for p in split['train']],
        'val': [str(p[0]) for p in split['val']],
        'test': [str(p[0]) for p in split['test']],
        'stats': {
            'total': n_total,
            'train': len(split['train']),
            'val': len(split['val']),
            'test': len(split['test'])
        }
    }
    with open(dataset_dir / "split_info.json", 'w') as f:
        json.dump(split_info, f, indent=2)

    return split


def create_dataloaders(
    config: dict,
    tile_size: int = 256,
    use_multiscale: bool = False
) -> Dict[str, DataLoader]:
    """
    Create train/val/test dataloaders.

    Args:
        config: Configuration dictionary from get_config()
        tile_size: Tile size for training
        use_multiscale: Whether to use MultiScaleDataset

    Returns:
        Dictionary with 'train', 'val', 'test' dataloaders
    """
    data_config = config['data']
    aug_config = config['augmentation']
    train_config = config['training']

    # Create or load split
    split = create_data_split(
        data_config.dataset_root,
        data_config.train_ratio,
        data_config.val_ratio,
        data_config.test_ratio
    )

    # Create augmentation pipelines
    train_transform = get_training_augmentation(aug_config, tile_size)
    val_transform = get_validation_augmentation(tile_size)

    # Create datasets
    DatasetClass = MultiScaleDataset if use_multiscale else ImperviousSurfaceDataset

    if use_multiscale:
        train_dataset = DatasetClass(
            image_paths=[p[0] for p in split['train']],
            mask_paths=[p[1] for p in split['train']],
            scales=data_config.tile_sizes,
            base_size=tile_size,
            transform=train_transform,
            mode='train'
        )
        val_dataset = DatasetClass(
            image_paths=[p[0] for p in split['val']],
            mask_paths=[p[1] for p in split['val']],
            scales=data_config.tile_sizes,
            base_size=tile_size,
            transform=val_transform,
            mode='val'
        )
        test_dataset = DatasetClass(
            image_paths=[p[0] for p in split['test']],
            mask_paths=[p[1] for p in split['test']],
            scales=data_config.tile_sizes,
            base_size=tile_size,
            transform=val_transform,
            mode='test'
        )
    else:
        train_dataset = DatasetClass(
            image_paths=[p[0] for p in split['train']],
            mask_paths=[p[1] for p in split['train']],
            tile_size=tile_size,
            transform=train_transform,
            mode='train'
        )
        val_dataset = DatasetClass(
            image_paths=[p[0] for p in split['val']],
            mask_paths=[p[1] for p in split['val']],
            tile_size=tile_size,
            transform=val_transform,
            mode='val'
        )
        test_dataset = DatasetClass(
            image_paths=[p[0] for p in split['test']],
            mask_paths=[p[1] for p in split['test']],
            tile_size=tile_size,
            transform=val_transform,
            mode='test'
        )

    # Create dataloaders
    dataloaders = {
        'train': DataLoader(
            train_dataset,
            batch_size=train_config.batch_size,
            shuffle=True,
            num_workers=train_config.num_workers,
            pin_memory=True,
            drop_last=True
        ),
        'val': DataLoader(
            val_dataset,
            batch_size=train_config.batch_size,
            shuffle=False,
            num_workers=train_config.num_workers,
            pin_memory=True
        ),
        'test': DataLoader(
            test_dataset,
            batch_size=train_config.batch_size,
            shuffle=False,
            num_workers=train_config.num_workers,
            pin_memory=True
        )
    }

    return dataloaders


class TileGenerator:
    """
    Generator for creating tiles from large GeoTIFF images.
    Used for inference on full images.
    """

    def __init__(
        self,
        image_path: Path,
        tile_size: int = 256,
        overlap: int = 64,
        batch_size: int = 16
    ):
        self.image_path = image_path
        self.tile_size = tile_size
        self.overlap = overlap
        self.batch_size = batch_size

        with rasterio.open(image_path) as src:
            self.height = src.height
            self.width = src.width
            self.num_bands = src.count
            self.profile = src.profile.copy()

        self.stride = tile_size - overlap
        self.num_tiles_x = (self.width - overlap) // self.stride
        self.num_tiles_y = (self.height - overlap) // self.stride

    def __len__(self):
        return self.num_tiles_x * self.num_tiles_y

    def get_tile_positions(self) -> List[Tuple[int, int, int, int]]:
        """Get all tile positions (row_start, col_start, row_end, col_end)"""
        positions = []
        for y in range(0, self.height - self.tile_size + 1, self.stride):
            for x in range(0, self.width - self.tile_size + 1, self.stride):
                positions.append((y, x, y + self.tile_size, x + self.tile_size))
        return positions

    def read_tile(self, row_start: int, col_start: int) -> np.ndarray:
        """Read a single tile from the image"""
        with rasterio.open(self.image_path) as src:
            window = Window(col_start, row_start, self.tile_size, self.tile_size)
            tile = src.read(window=window)
            tile = tile.transpose(1, 2, 0)  # (H, W, C)

            # Normalize
            if tile.dtype == np.uint16:
                tile = tile.astype(np.float32) / 65535.0
            elif tile.dtype == np.uint8:
                tile = tile.astype(np.float32) / 255.0
            else:
                tile = tile.astype(np.float32)

        return tile

    def iterate_batches(self):
        """Iterate over tiles in batches"""
        positions = self.get_tile_positions()

        for i in range(0, len(positions), self.batch_size):
            batch_positions = positions[i:i + self.batch_size]
            batch_tiles = []

            for y, x, _, _ in batch_positions:
                tile = self.read_tile(y, x)
                tile = torch.from_numpy(tile.transpose(2, 0, 1)).float()
                batch_tiles.append(tile)

            yield torch.stack(batch_tiles), batch_positions


if __name__ == "__main__":
    # Test dataset creation
    config = get_config()
    print("Dataset configuration:")
    print(f"  Dataset root: {config['data'].dataset_root}")
    print(f"  Tile sizes: {config['data'].tile_sizes}")
    print(f"  Number of classes: {config['classes'].num_classes}")
    print(f"  Class names: {config['classes'].class_names}")
