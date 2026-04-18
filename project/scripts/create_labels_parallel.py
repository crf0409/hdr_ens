#!/usr/bin/env python
"""
并行标签生成 - 使用线程池全功率处理
"""

import os
import sys
import json
import struct
import numpy as np
from pathlib import Path
from typing import List, Tuple
from PIL import Image, ImageDraw
import torch
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import multiprocessing as mp
import gc

PROJECT_ROOT = Path(__file__).parent.parent.parent
NUM_WORKERS = mp.cpu_count()  # 使用全部CPU核心


def read_shapefile_fast(shp_path: Path, shape_type: str = 'polygon') -> List[List[Tuple[float, float]]]:
    """快速读取shapefile"""
    shapes = []
    with open(shp_path, 'rb') as f:
        f.read(100)
        content = f.read()

    offset = 0
    while offset < len(content) - 8:
        record_length = struct.unpack('>i', content[offset+4:offset+8])[0] * 2
        offset += 8
        if offset + record_length > len(content):
            break
        record = content[offset:offset + record_length]
        offset += record_length

        if len(record) < 4:
            continue
        stype = struct.unpack('<i', record[:4])[0]
        if stype == 0:
            continue

        if (stype == 5 and shape_type == 'polygon') or (stype == 3 and shape_type == 'polyline'):
            try:
                num_parts = struct.unpack('<i', record[36:40])[0]
                num_points = struct.unpack('<i', record[40:44])[0]
                parts = [struct.unpack('<i', record[44+i*4:48+i*4])[0] for i in range(num_parts)]
                parts.append(num_points)

                points_offset = 44 + num_parts * 4
                points = [struct.unpack('<dd', record[points_offset+i*16:points_offset+(i+1)*16])
                          for i in range(num_points)]

                for i in range(num_parts):
                    shape = points[parts[i]:parts[i+1]]
                    if len(shape) >= (3 if shape_type == 'polygon' else 2):
                        shapes.append(shape)
            except:
                continue
    return shapes


def process_building_chunk(args):
    """处理一批建筑物"""
    buildings, width, height, transform, chunk_id = args
    xoff, yoff, xscale, yscale = transform

    img = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(img)

    for polygon in buildings:
        coords = []
        for x, y in polygon:
            px = int((x - xoff) / xscale)
            py = int((yoff - y) / yscale)
            px = max(0, min(width-1, px))
            py = max(0, min(height-1, py))
            coords.append((px, py))
        if len(coords) >= 3:
            try:
                draw.polygon(coords, fill=1)
            except:
                pass

    return np.array(img)


def process_road_chunk(args):
    """处理一批道路"""
    roads, width, height, transform, road_width, chunk_id = args
    xoff, yoff, xscale, yscale = transform

    img = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(img)

    for polyline in roads:
        coords = []
        for x, y in polyline:
            px = int((x - xoff) / xscale)
            py = int((yoff - y) / yscale)
            px = max(0, min(width-1, px))
            py = max(0, min(height-1, py))
            coords.append((px, py))
        if len(coords) >= 2:
            try:
                draw.line(coords, fill=1, width=road_width)
            except:
                pass

    return np.array(img)


def create_labels_parallel(
    buildings: List,
    roads: List,
    width: int,
    height: int,
    transform: Tuple,
    road_width: int = 5
) -> np.ndarray:
    """并行创建标签"""
    print(f"使用 {NUM_WORKERS} 个进程并行处理")
    labels = np.zeros((height, width), dtype=np.uint8)

    # 分块处理建筑物
    if buildings:
        chunk_size = max(1, len(buildings) // NUM_WORKERS)
        chunks = [buildings[i:i+chunk_size] for i in range(0, len(buildings), chunk_size)]

        print(f"处理 {len(buildings)} 个建筑物 ({len(chunks)} 个分块)...")

        args_list = [(chunk, width, height, transform, i) for i, chunk in enumerate(chunks)]

        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
            futures = [executor.submit(process_building_chunk, args) for args in args_list]
            for future in tqdm(as_completed(futures), total=len(futures), desc="建筑物"):
                result = future.result()
                labels = np.maximum(labels, result)

    # 分块处理道路
    if roads:
        chunk_size = max(1, len(roads) // NUM_WORKERS)
        chunks = [roads[i:i+chunk_size] for i in range(0, len(roads), chunk_size)]

        print(f"处理 {len(roads)} 条道路 ({len(chunks)} 个分块)...")

        args_list = [(chunk, width, height, transform, road_width, i) for i, chunk in enumerate(chunks)]

        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
            futures = [executor.submit(process_road_chunk, args) for args in args_list]
            for future in tqdm(as_completed(futures), total=len(futures), desc="道路"):
                result = future.result()
                labels[result > 0] = 2

    return labels


def extract_tile(args):
    """提取单个切片"""
    image_data, labels, x, y, tile_size, norm_params, bands = args

    img_tile = image_data[y:y+tile_size, x:x+tile_size, :].astype(np.float32)
    for b in range(bands):
        vmin, vmax = norm_params[b]
        if vmax > vmin:
            img_tile[:, :, b] = np.clip((img_tile[:, :, b] - vmin) / (vmax - vmin), 0, 1)

    img_tile = img_tile.transpose(2, 0, 1)
    label_tile = labels[y:y+tile_size, x:x+tile_size]

    return (
        torch.from_numpy(img_tile.copy()).float(),
        torch.from_numpy(label_tile.copy()).long(),
        x, y
    )


def extract_tiles_parallel(
    image_path: Path,
    header_path: Path,
    labels: np.ndarray,
    output_dir: Path,
    tile_size: int = 256,
    stride: int = 128,
    min_label_ratio: float = 0.05
):
    """并行提取切片"""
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

    print(f"\n读取影像: {samples}x{lines}, {bands}波段")

    # 内存映射读取
    image_data = np.memmap(image_path, dtype=dtype, mode='r')
    if interleave == 'bip':
        image_data = image_data.reshape((lines, samples, bands))
    elif interleave == 'bil':
        image_data = image_data.reshape((lines, bands, samples)).transpose(0, 2, 1)
    else:
        image_data = image_data.reshape((bands, lines, samples)).transpose(1, 2, 0)

    # 调整标签
    if labels.shape[0] != lines or labels.shape[1] != samples:
        h, w = min(labels.shape[0], lines), min(labels.shape[1], samples)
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

    # 扫描有效切片位置
    print("扫描有效切片...")
    valid_positions = []
    for y in range(0, lines - tile_size + 1, stride):
        for x in range(0, samples - tile_size + 1, stride):
            label_tile = labels[y:y+tile_size, x:x+tile_size]
            if np.sum(label_tile > 0) / (tile_size ** 2) >= min_label_ratio:
                valid_positions.append((x, y))

    print(f"有效切片: {len(valid_positions)}")

    # 并行提取切片
    print(f"使用 {NUM_WORKERS} 个线程提取切片...")

    batch_size = 500
    num_batches = (len(valid_positions) + batch_size - 1) // batch_size
    stats = {'total': len(valid_positions), 'class_counts': {i: 0 for i in range(5)}}

    tiles_info = []

    for batch_idx in tqdm(range(num_batches), desc="提取批次"):
        start = batch_idx * batch_size
        end = min((batch_idx + 1) * batch_size, len(valid_positions))

        batch_images = []
        batch_labels = []

        # 使用线程池并行提取
        positions = valid_positions[start:end]

        with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
            args_list = [(image_data, labels, x, y, tile_size, norm_params, bands)
                         for x, y in positions]
            futures = [executor.submit(extract_tile, args) for args in args_list]

            for future in as_completed(futures):
                img, lbl, x, y = future.result()
                batch_images.append(img)
                batch_labels.append(lbl)
                tiles_info.append({'x': x, 'y': y})

                for c in range(5):
                    stats['class_counts'][c] += (lbl.numpy() == c).sum()

        # 保存批次
        torch.save({
            'images': torch.stack(batch_images),
            'masks': torch.stack(batch_labels),
            'indices': list(range(start, end))
        }, output_dir / f'batch_{batch_idx:04d}.pt')

    # 保存元数据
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
    indices = np.random.permutation(len(valid_positions)).tolist()
    n_train, n_val = int(len(indices) * 0.7), int(len(indices) * 0.15)

    splits = {
        'train': indices[:n_train],
        'val': indices[n_train:n_train + n_val],
        'test': indices[n_train + n_val:]
    }
    with open(output_dir / 'splits.json', 'w') as f:
        json.dump(splits, f, indent=2)

    print(f"\n训练={len(splits['train'])}, 验证={len(splits['val'])}, 测试={len(splits['test'])}")

    # 类别统计
    print("\n类别统计:")
    total = sum(stats['class_counts'].values())
    for c, name in enumerate(['背景', '建筑物', '道路', '停车场', '广场']):
        cnt = stats['class_counts'][c]
        print(f"  {name}: {cnt:,} ({cnt/total*100:.2f}%)")

    return stats


def main():
    print("="*60)
    print(f"并行数据处理 (CPU核心: {NUM_WORKERS})")
    print("="*60)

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

    width, height = int(header['samples']), int(header['lines'])
    map_info = header.get('map info', '').strip('{}')
    parts = [p.strip() for p in map_info.split(',')]
    transform = (float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6]))

    print(f"影像: {width}x{height}")

    # 读取矢量数据
    print("\n读取矢量数据...")
    buildings = read_shapefile_fast(shp_dir / '建筑轮廓.shp', 'polygon')
    print(f"建筑物: {len(buildings)}")

    roads = []
    for name in ['主要道路.shp', '二级道路.shp', '其他道路.shp']:
        shp = shp_dir / name
        if shp.exists():
            r = read_shapefile_fast(shp, 'polyline')
            roads.extend(r)
            print(f"{name}: {len(r)}")

    # 并行创建标签
    print("\n创建标签...")
    labels = create_labels_parallel(buildings, roads, width, height, transform)

    # 保存标签
    labels_dir = PROJECT_ROOT / 'dataset' / 'labels'
    labels_dir.mkdir(parents=True, exist_ok=True)
    np.save(labels_dir / 'labels.npy', labels)

    unique, counts = np.unique(labels, return_counts=True)
    print("\n标签统计:")
    for val, cnt in zip(unique, counts):
        print(f"  类别{val}: {cnt:,} ({cnt/labels.size*100:.2f}%)")

    # 并行提取切片
    print("\n提取训练切片...")
    extract_tiles_parallel(image_path, header_path, labels, output_dir,
                           tile_size=256, stride=128, min_label_ratio=0.05)

    print("\n完成!")


if __name__ == '__main__':
    main()
