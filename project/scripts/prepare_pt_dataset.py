#!/usr/bin/env python
"""
数据预处理脚本：将训练数据转换为PyTorch .pt格式
优势：
1. 避免每次训练重复读取原始影像
2. 直接加载到GPU，加速训练
3. 预处理（归一化、切片）只需执行一次
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from tqdm import tqdm
import torch

# 尝试导入rasterio，如果没有则使用替代方案
try:
    import rasterio
    from rasterio.windows import Window
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    print("Warning: rasterio not found, using numpy-based loading")

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.parent


class TileExtractor:
    """
    从大影像中提取训练切片并保存为.pt格式
    """

    def __init__(
        self,
        tile_size: int = 256,
        stride: int = 128,
        num_classes: int = 5,
        normalize: bool = True
    ):
        self.tile_size = tile_size
        self.stride = stride
        self.num_classes = num_classes
        self.normalize = normalize

    def extract_tiles_from_envi(
        self,
        image_path: Path,
        header_path: Path,
        mask_path: Optional[Path] = None,
        mask_header_path: Optional[Path] = None,
        output_dir: Path = None,
        min_valid_ratio: float = 0.1
    ) -> Dict:
        """
        从ENVI格式影像提取切片

        Args:
            image_path: ENVI数据文件路径
            header_path: ENVI头文件路径
            mask_path: 标签文件路径（可选）
            mask_header_path: 标签头文件路径（可选）
            output_dir: 输出目录
            min_valid_ratio: 最小有效像素比例

        Returns:
            统计信息字典
        """
        # 解析ENVI头文件
        header = self._parse_envi_header(header_path)

        samples = int(header.get('samples', 0))
        lines = int(header.get('lines', 0))
        bands = int(header.get('bands', 1))
        data_type = int(header.get('data type', 4))
        interleave = header.get('interleave', 'bsq').lower()

        # ENVI数据类型映射
        dtype_map = {
            1: np.uint8, 2: np.int16, 3: np.int32,
            4: np.float32, 5: np.float64, 12: np.uint16,
            13: np.uint32, 14: np.int64, 15: np.uint64
        }
        dtype = dtype_map.get(data_type, np.float32)

        print(f"影像信息: {samples} x {lines}, {bands} 波段, 数据类型: {dtype}")

        # 读取ENVI数据
        print(f"读取影像: {image_path}")
        image_data = np.fromfile(image_path, dtype=dtype)

        if interleave == 'bip':
            image_data = image_data.reshape((lines, samples, bands))
            image_data = np.transpose(image_data, (2, 0, 1))
        elif interleave == 'bil':
            image_data = image_data.reshape((lines, bands, samples))
            image_data = np.transpose(image_data, (1, 0, 2))
        else:  # bsq
            image_data = image_data.reshape((bands, lines, samples))

        # 读取标签（如果提供）
        mask_data = None
        if mask_path and mask_path.exists():
            if mask_header_path:
                mask_header = self._parse_envi_header(mask_header_path)
                mask_dtype = dtype_map.get(int(mask_header.get('data type', 1)), np.uint8)
            else:
                mask_dtype = np.uint8

            print(f"读取标签: {mask_path}")
            mask_data = np.fromfile(mask_path, dtype=mask_dtype).reshape((lines, samples))

        # 提取切片
        return self._extract_and_save_tiles(
            image_data, mask_data, output_dir, min_valid_ratio
        )

    def extract_tiles_from_geotiff(
        self,
        image_path: Path,
        mask_path: Optional[Path] = None,
        output_dir: Path = None,
        min_valid_ratio: float = 0.1
    ) -> Dict:
        """
        从GeoTIFF格式影像提取切片
        """
        if not HAS_RASTERIO:
            raise ImportError("需要安装rasterio: conda install -c conda-forge rasterio")

        print(f"读取影像: {image_path}")
        with rasterio.open(image_path) as src:
            image_data = src.read()  # (C, H, W)

        mask_data = None
        if mask_path and mask_path.exists():
            print(f"读取标签: {mask_path}")
            with rasterio.open(mask_path) as src:
                mask_data = src.read(1)  # (H, W)

        return self._extract_and_save_tiles(
            image_data, mask_data, output_dir, min_valid_ratio
        )

    def _extract_and_save_tiles(
        self,
        image_data: np.ndarray,
        mask_data: Optional[np.ndarray],
        output_dir: Path,
        min_valid_ratio: float
    ) -> Dict:
        """
        提取切片并保存为.pt格式
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        bands, height, width = image_data.shape

        # 归一化
        if self.normalize:
            if image_data.dtype == np.uint16:
                image_data = image_data.astype(np.float32) / 65535.0
            elif image_data.dtype == np.uint8:
                image_data = image_data.astype(np.float32) / 255.0
            else:
                image_data = image_data.astype(np.float32)
                # 标准化到0-1
                for b in range(bands):
                    band_min = image_data[b].min()
                    band_max = image_data[b].max()
                    if band_max > band_min:
                        image_data[b] = (image_data[b] - band_min) / (band_max - band_min)

        stats = {
            'total_tiles': 0,
            'valid_tiles': 0,
            'tiles_per_class': {i: 0 for i in range(self.num_classes)},
            'tile_size': self.tile_size,
            'stride': self.stride,
            'image_shape': list(image_data.shape),
            'has_labels': mask_data is not None
        }

        tiles_data = []
        tiles_info = []

        print("提取切片...")
        total_positions = ((height - self.tile_size) // self.stride + 1) * \
                         ((width - self.tile_size) // self.stride + 1)

        pbar = tqdm(total=total_positions)

        for y in range(0, height - self.tile_size + 1, self.stride):
            for x in range(0, width - self.tile_size + 1, self.stride):
                stats['total_tiles'] += 1
                pbar.update(1)

                # 提取影像切片
                img_tile = image_data[:, y:y+self.tile_size, x:x+self.tile_size].copy()

                # 提取标签切片（如果有）
                if mask_data is not None:
                    mask_tile = mask_data[y:y+self.tile_size, x:x+self.tile_size].copy()

                    # 检查有效像素比例
                    valid_ratio = np.sum(mask_tile > 0) / (self.tile_size ** 2)
                    if valid_ratio < min_valid_ratio:
                        continue

                    # 统计类别
                    dominant_class = 0
                    max_count = 0
                    for c in range(self.num_classes):
                        count = np.sum(mask_tile == c)
                        if c > 0 and count > max_count:
                            max_count = count
                            dominant_class = c
                    stats['tiles_per_class'][dominant_class] += 1
                else:
                    mask_tile = None
                    valid_ratio = 1.0

                stats['valid_tiles'] += 1

                # 转换为tensor
                img_tensor = torch.from_numpy(img_tile).float()

                tile_info = {
                    'index': stats['valid_tiles'] - 1,
                    'x': x,
                    'y': y,
                    'valid_ratio': float(valid_ratio)
                }

                if mask_tile is not None:
                    mask_tensor = torch.from_numpy(mask_tile).long()
                    tiles_data.append((img_tensor, mask_tensor))
                else:
                    tiles_data.append((img_tensor, None))

                tiles_info.append(tile_info)

        pbar.close()

        print(f"\n有效切片: {stats['valid_tiles']} / {stats['total_tiles']}")

        # 保存为.pt文件
        print("保存.pt文件...")

        # 分批保存，避免内存问题
        batch_size = 1000
        num_batches = (len(tiles_data) + batch_size - 1) // batch_size

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(tiles_data))

            batch_images = torch.stack([t[0] for t in tiles_data[start_idx:end_idx]])

            if tiles_data[0][1] is not None:
                batch_masks = torch.stack([t[1] for t in tiles_data[start_idx:end_idx]])
            else:
                batch_masks = None

            batch_file = output_dir / f'batch_{batch_idx:04d}.pt'

            save_dict = {
                'images': batch_images,
                'masks': batch_masks,
                'indices': list(range(start_idx, end_idx))
            }

            torch.save(save_dict, batch_file)
            print(f"  保存: {batch_file} ({end_idx - start_idx} 切片)")

        # 保存元数据
        meta_file = output_dir / 'metadata.json'
        metadata = {
            'stats': stats,
            'tiles_info': tiles_info,
            'num_batches': num_batches,
            'batch_size': batch_size
        }

        with open(meta_file, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"\n数据保存完成: {output_dir}")
        print(f"  切片数量: {stats['valid_tiles']}")
        print(f"  批次数量: {num_batches}")
        if mask_data is not None:
            print(f"  类别分布: {stats['tiles_per_class']}")

        return stats

    def _parse_envi_header(self, header_path: Path) -> Dict:
        """解析ENVI头文件"""
        header = {}
        with open(header_path, 'r') as f:
            content = f.read()

        # 简单解析
        for line in content.split('\n'):
            if '=' in line:
                key, _, value = line.partition('=')
                key = key.strip().lower()
                value = value.strip().strip('{}')
                header[key] = value

        return header


class PTDataset(torch.utils.data.Dataset):
    """
    从.pt文件加载数据的Dataset类
    """

    def __init__(
        self,
        data_dir: Path,
        transform=None,
        mode: str = 'train'
    ):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.mode = mode

        # 加载元数据
        with open(self.data_dir / 'metadata.json') as f:
            self.metadata = json.load(f)

        self.num_samples = self.metadata['stats']['valid_tiles']
        self.batch_size = self.metadata['batch_size']
        self.num_batches = self.metadata['num_batches']

        # 缓存当前批次
        self._cached_batch_idx = -1
        self._cached_data = None

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # 计算所属批次
        batch_idx = idx // self.batch_size
        local_idx = idx % self.batch_size

        # 加载批次数据（带缓存）
        if batch_idx != self._cached_batch_idx:
            batch_file = self.data_dir / f'batch_{batch_idx:04d}.pt'
            self._cached_data = torch.load(batch_file)
            self._cached_batch_idx = batch_idx

        image = self._cached_data['images'][local_idx]

        if self._cached_data['masks'] is not None:
            mask = self._cached_data['masks'][local_idx]
        else:
            mask = torch.zeros(image.shape[1:], dtype=torch.long)

        # 应用数据增强
        if self.transform is not None:
            # 转换为HWC格式用于albumentations
            image_np = image.numpy().transpose(1, 2, 0)
            mask_np = mask.numpy()

            transformed = self.transform(image=image_np, mask=mask_np)
            image = torch.from_numpy(transformed['image'].transpose(2, 0, 1)).float()
            mask = torch.from_numpy(transformed['mask']).long()

        return {
            'image': image,
            'mask': mask,
            'index': idx
        }


def create_data_splits(
    data_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
):
    """
    创建数据集划分
    """
    np.random.seed(seed)

    # 加载元数据
    with open(data_dir / 'metadata.json') as f:
        metadata = json.load(f)

    num_samples = metadata['stats']['valid_tiles']
    indices = np.random.permutation(num_samples)

    n_train = int(num_samples * train_ratio)
    n_val = int(num_samples * val_ratio)

    splits = {
        'train': indices[:n_train].tolist(),
        'val': indices[n_train:n_train + n_val].tolist(),
        'test': indices[n_train + n_val:].tolist()
    }

    # 保存划分信息
    splits_file = data_dir / 'splits.json'
    with open(splits_file, 'w') as f:
        json.dump(splits, f, indent=2)

    print(f"数据集划分:")
    print(f"  训练集: {len(splits['train'])}")
    print(f"  验证集: {len(splits['val'])}")
    print(f"  测试集: {len(splits['test'])}")

    return splits


def main():
    parser = argparse.ArgumentParser(description='将数据转换为.pt格式')
    parser.add_argument('--image', type=str, required=True, help='影像文件路径')
    parser.add_argument('--header', type=str, default=None, help='ENVI头文件路径（ENVI格式需要）')
    parser.add_argument('--mask', type=str, default=None, help='标签文件路径')
    parser.add_argument('--mask_header', type=str, default=None, help='标签头文件路径')
    parser.add_argument('--output', type=str, required=True, help='输出目录')
    parser.add_argument('--tile_size', type=int, default=256, help='切片大小')
    parser.add_argument('--stride', type=int, default=128, help='步长')
    parser.add_argument('--min_valid', type=float, default=0.1, help='最小有效像素比例')
    parser.add_argument('--format', type=str, choices=['envi', 'tiff'], default='envi',
                        help='影像格式')

    args = parser.parse_args()

    extractor = TileExtractor(
        tile_size=args.tile_size,
        stride=args.stride
    )

    if args.format == 'envi':
        if not args.header:
            # 尝试自动查找头文件
            image_path = Path(args.image)
            header_candidates = [
                image_path.with_suffix('.hdr'),
                image_path.with_suffix('.HDR'),
                Path(str(image_path) + '.hdr'),
                Path(str(image_path) + '.HDR')
            ]
            for h in header_candidates:
                if h.exists():
                    args.header = str(h)
                    break

            if not args.header:
                raise ValueError("找不到ENVI头文件，请使用--header指定")

        stats = extractor.extract_tiles_from_envi(
            image_path=Path(args.image),
            header_path=Path(args.header),
            mask_path=Path(args.mask) if args.mask else None,
            mask_header_path=Path(args.mask_header) if args.mask_header else None,
            output_dir=Path(args.output),
            min_valid_ratio=args.min_valid
        )
    else:
        stats = extractor.extract_tiles_from_geotiff(
            image_path=Path(args.image),
            mask_path=Path(args.mask) if args.mask else None,
            output_dir=Path(args.output),
            min_valid_ratio=args.min_valid
        )

    # 创建数据集划分
    create_data_splits(Path(args.output))


if __name__ == '__main__':
    main()
