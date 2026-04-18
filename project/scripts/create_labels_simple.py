#!/usr/bin/env python
"""
简单的标签生成脚本
使用shapefile库读取矢量数据，不依赖重型GIS库
"""

import os
import sys
import json
import struct
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import torch
from tqdm import tqdm

# 简单的Shapefile读取器
@dataclass
class BoundingBox:
    xmin: float
    ymin: float
    xmax: float
    ymax: float


def read_shapefile_header(shp_path: Path) -> Tuple[int, BoundingBox]:
    """读取shapefile头信息"""
    with open(shp_path, 'rb') as f:
        # 文件代码 (big endian)
        file_code = struct.unpack('>i', f.read(4))[0]
        assert file_code == 9994, "Not a valid shapefile"

        # 跳过未使用字节
        f.read(20)

        # 文件长度 (big endian, 16-bit words)
        file_length = struct.unpack('>i', f.read(4))[0] * 2

        # 版本 (little endian)
        version = struct.unpack('<i', f.read(4))[0]

        # Shape类型
        shape_type = struct.unpack('<i', f.read(4))[0]

        # 边界框
        xmin, ymin, xmax, ymax = struct.unpack('<dddd', f.read(32))
        bbox = BoundingBox(xmin, ymin, xmax, ymax)

        return shape_type, bbox


def read_polygon_shapefile(shp_path: Path) -> List[List[Tuple[float, float]]]:
    """读取多边形shapefile"""
    polygons = []

    with open(shp_path, 'rb') as f:
        # 跳过100字节头
        f.read(100)

        while True:
            # 读取记录头
            header = f.read(8)
            if len(header) < 8:
                break

            record_number = struct.unpack('>i', header[:4])[0]
            content_length = struct.unpack('>i', header[4:])[0] * 2

            # 读取记录内容
            content = f.read(content_length)
            if len(content) < content_length:
                break

            # Shape类型
            shape_type = struct.unpack('<i', content[:4])[0]

            if shape_type == 0:  # Null shape
                continue
            elif shape_type == 5:  # Polygon
                # 边界框
                # xmin, ymin, xmax, ymax = struct.unpack('<dddd', content[4:36])

                # 部件数和点数
                num_parts = struct.unpack('<i', content[36:40])[0]
                num_points = struct.unpack('<i', content[40:44])[0]

                # 部件索引
                parts_offset = 44
                parts = []
                for i in range(num_parts):
                    idx = struct.unpack('<i', content[parts_offset + i*4:parts_offset + (i+1)*4])[0]
                    parts.append(idx)
                parts.append(num_points)

                # 点坐标
                points_offset = parts_offset + num_parts * 4
                points = []
                for i in range(num_points):
                    x, y = struct.unpack('<dd', content[points_offset + i*16:points_offset + (i+1)*16])
                    points.append((x, y))

                # 按部件分组
                for i in range(num_parts):
                    start = parts[i]
                    end = parts[i + 1]
                    polygon = points[start:end]
                    if len(polygon) >= 3:
                        polygons.append(polygon)

    return polygons


def read_polyline_shapefile(shp_path: Path) -> List[List[Tuple[float, float]]]:
    """读取折线shapefile"""
    polylines = []

    with open(shp_path, 'rb') as f:
        f.read(100)  # 跳过头

        while True:
            header = f.read(8)
            if len(header) < 8:
                break

            content_length = struct.unpack('>i', header[4:])[0] * 2
            content = f.read(content_length)
            if len(content) < content_length:
                break

            shape_type = struct.unpack('<i', content[:4])[0]

            if shape_type == 0:
                continue
            elif shape_type == 3:  # PolyLine
                num_parts = struct.unpack('<i', content[36:40])[0]
                num_points = struct.unpack('<i', content[40:44])[0]

                parts_offset = 44
                parts = []
                for i in range(num_parts):
                    idx = struct.unpack('<i', content[parts_offset + i*4:parts_offset + (i+1)*4])[0]
                    parts.append(idx)
                parts.append(num_points)

                points_offset = parts_offset + num_parts * 4
                points = []
                for i in range(num_points):
                    x, y = struct.unpack('<dd', content[points_offset + i*16:points_offset + (i+1)*16])
                    points.append((x, y))

                for i in range(num_parts):
                    start = parts[i]
                    end = parts[i + 1]
                    polyline = points[start:end]
                    if len(polyline) >= 2:
                        polylines.append(polyline)

    return polylines


def polygon_to_mask(polygon: List[Tuple[float, float]],
                    width: int, height: int,
                    transform: Tuple[float, float, float, float]) -> np.ndarray:
    """将多边形转换为栅格掩码"""
    xoff, yoff, xscale, yscale = transform

    # 转换为像素坐标
    pixel_coords = []
    for x, y in polygon:
        px = int((x - xoff) / xscale)
        py = int((yoff - y) / yscale)  # y轴反向
        pixel_coords.append((px, py))

    # 使用扫描线算法填充多边形
    mask = np.zeros((height, width), dtype=np.uint8)

    if len(pixel_coords) < 3:
        return mask

    # 简单的多边形填充
    from PIL import Image, ImageDraw
    img = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(img)
    draw.polygon(pixel_coords, fill=1)
    mask = np.array(img)

    return mask


def polyline_to_mask(polyline: List[Tuple[float, float]],
                     width: int, height: int,
                     transform: Tuple[float, float, float, float],
                     line_width: int = 3) -> np.ndarray:
    """将折线转换为栅格掩码"""
    xoff, yoff, xscale, yscale = transform

    pixel_coords = []
    for x, y in polyline:
        px = int((x - xoff) / xscale)
        py = int((yoff - y) / yscale)
        pixel_coords.append((px, py))

    from PIL import Image, ImageDraw
    img = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(img)
    if len(pixel_coords) >= 2:
        draw.line(pixel_coords, fill=1, width=line_width)
    mask = np.array(img)

    return mask


def create_labels_from_shapefiles(
    buildings_shp: Path,
    roads_shps: List[Path],
    output_path: Path,
    image_width: int,
    image_height: int,
    transform: Tuple[float, float, float, float],
    road_width: int = 5
) -> np.ndarray:
    """
    从shapefiles创建标签图像

    Args:
        buildings_shp: 建筑物shapefile
        roads_shps: 道路shapefiles列表
        output_path: 输出路径
        image_width: 影像宽度（像素）
        image_height: 影像高度（像素）
        transform: (xoff, yoff, xscale, yscale)
        road_width: 道路线宽（像素）

    Returns:
        标签数组 (height, width)
    """
    print(f"创建标签: {image_width}x{image_height}")

    # 初始化标签（0=背景）
    labels = np.zeros((image_height, image_width), dtype=np.uint8)

    # 读取并栅格化建筑物
    if buildings_shp.exists():
        print(f"处理建筑物: {buildings_shp}")
        buildings = read_polygon_shapefile(buildings_shp)
        print(f"  读取到 {len(buildings)} 个建筑物")

        for polygon in tqdm(buildings, desc="栅格化建筑物"):
            mask = polygon_to_mask(polygon, image_width, image_height, transform)
            labels[mask > 0] = 1  # 建筑物=1

    # 读取并栅格化道路
    for road_shp in roads_shps:
        if road_shp.exists():
            print(f"处理道路: {road_shp}")
            roads = read_polyline_shapefile(road_shp)
            print(f"  读取到 {len(roads)} 条道路")

            for polyline in tqdm(roads, desc=f"栅格化道路"):
                mask = polyline_to_mask(polyline, image_width, image_height, transform, road_width)
                labels[mask > 0] = 2  # 道路=2

    # 保存标签
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path.with_suffix('.npy'), labels)

    # 统计
    unique, counts = np.unique(labels, return_counts=True)
    print("\n标签统计:")
    class_names = {0: '背景', 1: '建筑物', 2: '道路', 3: '停车场', 4: '广场'}
    for val, cnt in zip(unique, counts):
        pct = cnt / labels.size * 100
        print(f"  {class_names.get(val, f'类别{val}')}: {cnt:,} ({pct:.2f}%)")

    return labels


def extract_tiles_with_labels(
    image_path: Path,
    image_header: Path,
    labels: np.ndarray,
    output_dir: Path,
    tile_size: int = 256,
    stride: int = 128,
    min_label_ratio: float = 0.1
) -> Dict:
    """
    从影像和标签中提取切片并保存为.pt格式

    Args:
        image_path: ENVI影像路径
        image_header: ENVI头文件路径
        labels: 标签数组
        output_dir: 输出目录
        tile_size: 切片大小
        stride: 步长
        min_label_ratio: 最小标签像素比例
    """
    # 读取ENVI头文件
    header = {}
    with open(image_header, 'r') as f:
        for line in f:
            if '=' in line:
                key, _, value = line.partition('=')
                header[key.strip().lower()] = value.strip()

    samples = int(header.get('samples', 0))
    lines = int(header.get('lines', 0))
    bands = int(header.get('bands', 1))
    data_type = int(header.get('data type', 4))
    interleave = header.get('interleave', 'bsq').lower()

    dtype_map = {
        1: np.uint8, 2: np.int16, 3: np.int32,
        4: np.float32, 5: np.float64, 12: np.uint16,
    }
    dtype = dtype_map.get(data_type, np.float32)

    print(f"\n读取影像: {samples}x{lines}, {bands}波段")

    # 读取影像数据
    image_data = np.fromfile(image_path, dtype=dtype)
    if interleave == 'bip':
        image_data = image_data.reshape((lines, samples, bands)).transpose(2, 0, 1)
    elif interleave == 'bil':
        image_data = image_data.reshape((lines, bands, samples)).transpose(1, 0, 2)
    else:
        image_data = image_data.reshape((bands, lines, samples))

    # 归一化
    if dtype == np.uint16:
        image_data = image_data.astype(np.float32) / 65535.0
    elif dtype == np.uint8:
        image_data = image_data.astype(np.float32) / 255.0
    else:
        image_data = image_data.astype(np.float32)
        for b in range(bands):
            bmin, bmax = image_data[b].min(), image_data[b].max()
            if bmax > bmin:
                image_data[b] = (image_data[b] - bmin) / (bmax - bmin)

    # 确保标签尺寸匹配
    if labels.shape != (lines, samples):
        print(f"警告: 标签尺寸 {labels.shape} 与影像 ({lines}, {samples}) 不匹配")
        # 裁剪或填充
        h = min(labels.shape[0], lines)
        w = min(labels.shape[1], samples)
        labels = labels[:h, :w]

    # 提取切片
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tiles_data = []
    tiles_info = []
    stats = {
        'total': 0,
        'valid': 0,
        'class_counts': {i: 0 for i in range(5)}
    }

    height, width = lines, samples

    print(f"提取切片 (tile_size={tile_size}, stride={stride})...")
    for y in tqdm(range(0, height - tile_size + 1, stride)):
        for x in range(0, width - tile_size + 1, stride):
            stats['total'] += 1

            # 提取切片
            img_tile = image_data[:, y:y+tile_size, x:x+tile_size]
            label_tile = labels[y:y+tile_size, x:x+tile_size]

            # 检查标签比例
            labeled_ratio = np.sum(label_tile > 0) / (tile_size ** 2)
            if labeled_ratio < min_label_ratio:
                continue

            stats['valid'] += 1

            # 统计类别
            for c in range(5):
                stats['class_counts'][c] += np.sum(label_tile == c)

            # 转换为tensor
            img_tensor = torch.from_numpy(img_tile.copy()).float()
            label_tensor = torch.from_numpy(label_tile.copy()).long()

            tiles_data.append((img_tensor, label_tensor))
            tiles_info.append({'x': x, 'y': y, 'label_ratio': float(labeled_ratio)})

    print(f"\n有效切片: {stats['valid']} / {stats['total']}")

    # 分批保存
    batch_size = 500
    num_batches = (len(tiles_data) + batch_size - 1) // batch_size

    print(f"保存 {num_batches} 个批次...")
    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min((batch_idx + 1) * batch_size, len(tiles_data))

        batch_images = torch.stack([t[0] for t in tiles_data[start:end]])
        batch_labels = torch.stack([t[1] for t in tiles_data[start:end]])

        torch.save({
            'images': batch_images,
            'masks': batch_labels,
            'indices': list(range(start, end))
        }, output_dir / f'batch_{batch_idx:04d}.pt')

    # 保存元数据
    metadata = {
        'stats': stats,
        'tiles_info': tiles_info,
        'num_batches': num_batches,
        'batch_size': batch_size,
        'tile_size': tile_size,
        'image_shape': [bands, height, width]
    }
    with open(output_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    # 创建数据集划分
    np.random.seed(42)
    indices = np.random.permutation(len(tiles_data)).tolist()
    n_train = int(len(indices) * 0.7)
    n_val = int(len(indices) * 0.15)

    splits = {
        'train': indices[:n_train],
        'val': indices[n_train:n_train + n_val],
        'test': indices[n_train + n_val:]
    }
    with open(output_dir / 'splits.json', 'w') as f:
        json.dump(splits, f, indent=2)

    print(f"\n数据集划分:")
    print(f"  训练: {len(splits['train'])}")
    print(f"  验证: {len(splits['val'])}")
    print(f"  测试: {len(splits['test'])}")

    return stats


if __name__ == '__main__':
    # 路径设置
    PROJECT_ROOT = Path(__file__).parent.parent.parent

    # Shapefile路径
    shp_dir = PROJECT_ROOT / 'dataset' / 'raw' / 'admin_boundary' / '金庭镇_行政边界'
    buildings_shp = shp_dir / '建筑轮廓.shp'
    roads_shps = [
        shp_dir / '主要道路.shp',
        shp_dir / '二级道路.shp',
        shp_dir / '其他道路.shp'
    ]

    # 影像路径
    image_path = PROJECT_ROOT / '112处理' / '112' / 'mosaic2'
    image_header = PROJECT_ROOT / '112处理' / '112' / 'mosaic2.hdr'

    # 输出路径
    labels_output = PROJECT_ROOT / 'dataset' / 'labels' / 'labels'
    pt_output = PROJECT_ROOT / 'dataset' / 'pt_data'

    # 从ENVI头文件获取影像信息
    header = {}
    with open(image_header, 'r') as f:
        for line in f:
            if '=' in line:
                key, _, value = line.partition('=')
                header[key.strip().lower()] = value.strip()

    image_width = int(header['samples'])
    image_height = int(header['lines'])

    # 解析地理变换参数 (map info)
    map_info = header.get('map info', '')
    if map_info:
        parts = [p.strip() for p in map_info.strip('{}').split(',')]
        xoff = float(parts[3])
        yoff = float(parts[4])
        xscale = float(parts[5])
        yscale = float(parts[6])
        transform = (xoff, yoff, xscale, yscale)
    else:
        print("警告: 无法解析地理变换参数")
        sys.exit(1)

    print(f"影像尺寸: {image_width} x {image_height}")
    print(f"地理变换: {transform}")

    # 步骤1: 创建标签
    print("\n" + "="*50)
    print("步骤1: 从Shapefile创建标签")
    print("="*50)

    labels = create_labels_from_shapefiles(
        buildings_shp=buildings_shp,
        roads_shps=roads_shps,
        output_path=labels_output,
        image_width=image_width,
        image_height=image_height,
        transform=transform,
        road_width=5  # 道路宽度（像素）
    )

    # 步骤2: 提取切片
    print("\n" + "="*50)
    print("步骤2: 提取训练切片")
    print("="*50)

    stats = extract_tiles_with_labels(
        image_path=image_path,
        image_header=image_header,
        labels=labels,
        output_dir=pt_output,
        tile_size=256,
        stride=128,
        min_label_ratio=0.05
    )

    print("\n完成！")
