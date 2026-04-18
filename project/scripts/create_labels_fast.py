#!/usr/bin/env python
"""
快速标签生成脚本 - 使用批处理优化
"""

import os
import sys
import json
import struct
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
from PIL import Image, ImageDraw
import torch
from tqdm import tqdm
import gc

PROJECT_ROOT = Path(__file__).parent.parent.parent


def read_shapefile_fast(shp_path: Path, shape_type: str = 'polygon') -> List[List[Tuple[float, float]]]:
    """快速读取shapefile"""
    shapes = []

    with open(shp_path, 'rb') as f:
        f.read(100)  # 跳过头

        # 预读整个文件
        content = f.read()

    offset = 0
    while offset < len(content) - 8:
        # 记录头
        record_length = struct.unpack('>i', content[offset+4:offset+8])[0] * 2
        offset += 8

        if offset + record_length > len(content):
            break

        record = content[offset:offset + record_length]
        offset += record_length

        if len(record) < 4:
            continue

        stype = struct.unpack('<i', record[:4])[0]

        if stype == 0:  # Null
            continue

        if (stype == 5 and shape_type == 'polygon') or (stype == 3 and shape_type == 'polyline'):
            try:
                num_parts = struct.unpack('<i', record[36:40])[0]
                num_points = struct.unpack('<i', record[40:44])[0]

                parts = []
                for i in range(num_parts):
                    idx = struct.unpack('<i', record[44 + i*4:48 + i*4])[0]
                    parts.append(idx)
                parts.append(num_points)

                points_offset = 44 + num_parts * 4
                points = []
                for i in range(num_points):
                    x, y = struct.unpack('<dd', record[points_offset + i*16:points_offset + (i+1)*16])
                    points.append((x, y))

                for i in range(num_parts):
                    shape = points[parts[i]:parts[i+1]]
                    if len(shape) >= (3 if shape_type == 'polygon' else 2):
                        shapes.append(shape)
            except:
                continue

    return shapes


def create_labels_batch(
    buildings: List[List[Tuple[float, float]]],
    roads: List[List[Tuple[float, float]]],
    width: int,
    height: int,
    transform: Tuple[float, float, float, float],
    road_width: int = 5,
    chunk_size: int = 1000
) -> np.ndarray:
    """批量创建标签"""
    xoff, yoff, xscale, yscale = transform

    print(f"创建标签图像: {width}x{height}")
    labels = np.zeros((height, width), dtype=np.uint8)

    # 处理建筑物
    if buildings:
        print(f"处理 {len(buildings)} 个建筑物...")
        img = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(img)

        for i, polygon in enumerate(tqdm(buildings, desc="建筑物")):
            # 转换坐标
            coords = []
            for x, y in polygon:
                px = int((x - xoff) / xscale)
                py = int((yoff - y) / yscale)
                # 边界检查
                px = max(0, min(width-1, px))
                py = max(0, min(height-1, py))
                coords.append((px, py))

            if len(coords) >= 3:
                try:
                    draw.polygon(coords, fill=1)
                except:
                    pass

            # 定期释放内存
            if (i + 1) % 10000 == 0:
                gc.collect()

        labels = np.maximum(labels, np.array(img))
        del img, draw
        gc.collect()

    # 处理道路
    if roads:
        print(f"处理 {len(roads)} 条道路...")
        img = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(img)

        for polyline in tqdm(roads, desc="道路"):
            coords = []
            for x, y in polyline:
                px = int((x - xoff) / xscale)
                py = int((yoff - y) / yscale)
                px = max(0, min(width-1, px))
                py = max(0, min(height-1, py))
                coords.append((px, py))

            if len(coords) >= 2:
                try:
                    draw.line(coords, fill=2, width=road_width)
                except:
                    pass

        road_mask = np.array(img)
        labels[road_mask > 0] = 2
        del img, draw, road_mask
        gc.collect()

    return labels


def extract_tiles_to_pt(
    image_path: Path,
    header_path: Path,
    labels: np.ndarray,
    output_dir: Path,
    tile_size: int = 256,
    stride: int = 128,
    min_label_ratio: float = 0.05
):
    """提取切片并保存为PT格式"""
    # 读取头文件
    header = {}
    with open(header_path, 'r') as f:
        for line in f:
            if '=' in line:
                key, _, value = line.partition('=')
                header[key.strip().lower()] = value.strip()

    samples = int(header['samples'])
    lines = int(header['lines'])
    bands = int(header['bands'])
    data_type = int(header.get('data type', 4))
    interleave = header.get('interleave', 'bsq').lower()

    dtype_map = {1: np.uint8, 2: np.int16, 4: np.float32, 12: np.uint16}
    dtype = dtype_map.get(data_type, np.float32)

    print(f"\n读取影像: {samples}x{lines}, {bands}波段, 类型={dtype}")

    # 内存映射读取大文件
    image_data = np.memmap(image_path, dtype=dtype, mode='r')

    if interleave == 'bip':
        image_data = image_data.reshape((lines, samples, bands))
    elif interleave == 'bil':
        image_data = image_data.reshape((lines, bands, samples)).transpose(0, 2, 1)
    else:  # bsq
        image_data = image_data.reshape((bands, lines, samples)).transpose(1, 2, 0)

    # 调整标签尺寸
    if labels.shape[0] != lines or labels.shape[1] != samples:
        print(f"调整标签尺寸: {labels.shape} -> ({lines}, {samples})")
        h = min(labels.shape[0], lines)
        w = min(labels.shape[1], samples)
        labels_adj = np.zeros((lines, samples), dtype=np.uint8)
        labels_adj[:h, :w] = labels[:h, :w]
        labels = labels_adj

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 计算归一化参数
    print("计算归一化参数...")
    norm_params = []
    for b in range(bands):
        band_data = image_data[:1000, :1000, b].astype(np.float32)
        vmin, vmax = np.percentile(band_data, [2, 98])
        norm_params.append((float(vmin), float(vmax)))
        print(f"  波段{b}: min={vmin:.2f}, max={vmax:.2f}")

    # 提取切片
    print(f"\n提取切片 (size={tile_size}, stride={stride})...")

    valid_tiles = []
    height, width = lines, samples

    # 先扫描有效切片
    for y in range(0, height - tile_size + 1, stride):
        for x in range(0, width - tile_size + 1, stride):
            label_tile = labels[y:y+tile_size, x:x+tile_size]
            label_ratio = np.sum(label_tile > 0) / (tile_size ** 2)
            if label_ratio >= min_label_ratio:
                valid_tiles.append((x, y, label_ratio))

    print(f"有效切片: {len(valid_tiles)}")

    # 批量保存
    batch_size = 500
    num_batches = (len(valid_tiles) + batch_size - 1) // batch_size

    stats = {'total': len(valid_tiles), 'class_counts': {i: 0 for i in range(5)}}

    for batch_idx in tqdm(range(num_batches), desc="保存批次"):
        start = batch_idx * batch_size
        end = min((batch_idx + 1) * batch_size, len(valid_tiles))

        batch_images = []
        batch_labels = []

        for x, y, _ in valid_tiles[start:end]:
            # 读取并归一化影像切片
            img_tile = image_data[y:y+tile_size, x:x+tile_size, :].astype(np.float32)
            for b in range(bands):
                vmin, vmax = norm_params[b]
                if vmax > vmin:
                    img_tile[:, :, b] = (img_tile[:, :, b] - vmin) / (vmax - vmin)
                    img_tile[:, :, b] = np.clip(img_tile[:, :, b], 0, 1)

            # 转换为CHW格式
            img_tile = img_tile.transpose(2, 0, 1)

            # 标签切片
            label_tile = labels[y:y+tile_size, x:x+tile_size]

            batch_images.append(torch.from_numpy(img_tile.copy()).float())
            batch_labels.append(torch.from_numpy(label_tile.copy()).long())

            # 统计类别
            for c in range(5):
                stats['class_counts'][c] += np.sum(label_tile == c)

        # 保存批次
        torch.save({
            'images': torch.stack(batch_images),
            'masks': torch.stack(batch_labels),
            'indices': list(range(start, end))
        }, output_dir / f'batch_{batch_idx:04d}.pt')

    # 保存元数据
    tiles_info = [{'x': x, 'y': y, 'label_ratio': r} for x, y, r in valid_tiles]

    metadata = {
        'stats': stats,
        'tiles_info': tiles_info,
        'num_batches': num_batches,
        'batch_size': batch_size,
        'tile_size': tile_size,
        'norm_params': norm_params
    }
    with open(output_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    # 数据集划分
    np.random.seed(42)
    indices = np.random.permutation(len(valid_tiles)).tolist()
    n_train = int(len(indices) * 0.7)
    n_val = int(len(indices) * 0.15)

    splits = {
        'train': indices[:n_train],
        'val': indices[n_train:n_train + n_val],
        'test': indices[n_train + n_val:]
    }
    with open(output_dir / 'splits.json', 'w') as f:
        json.dump(splits, f, indent=2)

    print(f"\n数据集划分: 训练={len(splits['train'])}, 验证={len(splits['val'])}, 测试={len(splits['test'])}")

    # 类别统计
    print("\n类别统计:")
    class_names = ['背景', '建筑物', '道路', '停车场', '广场']
    total = sum(stats['class_counts'].values())
    for c, name in enumerate(class_names):
        cnt = stats['class_counts'][c]
        pct = cnt / total * 100 if total > 0 else 0
        print(f"  {name}: {cnt:,} ({pct:.2f}%)")

    return stats


def main():
    print("="*60)
    print("快速标签生成与数据提取")
    print("="*60)

    # 路径
    shp_dir = PROJECT_ROOT / 'dataset' / 'raw' / 'admin_boundary' / '金庭镇_行政边界'
    image_path = PROJECT_ROOT / '112处理' / '112' / 'mosaic2'
    header_path = PROJECT_ROOT / '112处理' / '112' / 'mosaic2.hdr'
    output_dir = PROJECT_ROOT / 'dataset' / 'pt_data'

    # 读取影像参数
    header = {}
    with open(header_path, 'r') as f:
        for line in f:
            if '=' in line:
                key, _, value = line.partition('=')
                header[key.strip().lower()] = value.strip()

    width = int(header['samples'])
    height = int(header['lines'])

    # 解析地理变换
    map_info = header.get('map info', '').strip('{}')
    parts = [p.strip() for p in map_info.split(',')]
    xoff = float(parts[3])
    yoff = float(parts[4])
    xscale = float(parts[5])
    yscale = float(parts[6])
    transform = (xoff, yoff, xscale, yscale)

    print(f"影像尺寸: {width} x {height}")
    print(f"地理变换: xoff={xoff}, yoff={yoff}, xscale={xscale}, yscale={yscale}")

    # 步骤1: 读取shapefiles
    print("\n" + "-"*40)
    print("步骤1: 读取矢量数据")
    print("-"*40)

    buildings_shp = shp_dir / '建筑轮廓.shp'
    roads_shps = [
        shp_dir / '主要道路.shp',
        shp_dir / '二级道路.shp',
        shp_dir / '其他道路.shp'
    ]

    print(f"读取建筑物: {buildings_shp}")
    buildings = read_shapefile_fast(buildings_shp, 'polygon')
    print(f"  读取到 {len(buildings)} 个建筑物")

    roads = []
    for road_shp in roads_shps:
        if road_shp.exists():
            print(f"读取道路: {road_shp}")
            r = read_shapefile_fast(road_shp, 'polyline')
            print(f"  读取到 {len(r)} 条道路")
            roads.extend(r)

    # 步骤2: 创建标签
    print("\n" + "-"*40)
    print("步骤2: 栅格化标签")
    print("-"*40)

    labels = create_labels_batch(
        buildings=buildings,
        roads=roads,
        width=width,
        height=height,
        transform=transform,
        road_width=5
    )

    # 保存标签
    labels_dir = PROJECT_ROOT / 'dataset' / 'labels'
    labels_dir.mkdir(parents=True, exist_ok=True)
    np.save(labels_dir / 'labels.npy', labels)
    print(f"标签已保存: {labels_dir / 'labels.npy'}")

    # 标签统计
    unique, counts = np.unique(labels, return_counts=True)
    print("\n标签统计:")
    class_names = ['背景', '建筑物', '道路']
    for val, cnt in zip(unique, counts):
        pct = cnt / labels.size * 100
        name = class_names[val] if val < len(class_names) else f'类别{val}'
        print(f"  {name}: {cnt:,} ({pct:.2f}%)")

    # 步骤3: 提取切片
    print("\n" + "-"*40)
    print("步骤3: 提取训练切片")
    print("-"*40)

    stats = extract_tiles_to_pt(
        image_path=image_path,
        header_path=header_path,
        labels=labels,
        output_dir=output_dir,
        tile_size=256,
        stride=128,
        min_label_ratio=0.05
    )

    print("\n" + "="*60)
    print("完成!")
    print("="*60)


if __name__ == '__main__':
    main()
