"""
Data preprocessing utilities for:
- Converting ENVI format to GeoTIFF
- Creating training tiles from labeled data
- Sample balancing and augmentation
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import rasterio
from rasterio.windows import Window
from rasterio.enums import Resampling
from rasterio.crs import CRS
from rasterio.transform import from_bounds, Affine
from tqdm import tqdm
import shutil


def read_envi_header(header_path: Path) -> Dict:
    """Parse ENVI header file"""
    header = {}
    with open(header_path, 'r') as f:
        content = f.read()

    # Parse key-value pairs
    lines = content.replace('\n', ' ').split()
    i = 0
    while i < len(lines):
        if '=' in lines[i]:
            key, _, value = lines[i].partition('=')
            key = key.strip()
            value = value.strip()

            # Handle multi-value fields
            if value.startswith('{'):
                # Collect until closing brace
                while '}' not in value and i < len(lines) - 1:
                    i += 1
                    value += ' ' + lines[i]
                value = value.strip('{}').strip()

            header[key.lower()] = value
        i += 1

    return header


def envi_to_geotiff(
    envi_path: Path,
    header_path: Path,
    output_path: Path,
    compress: bool = True
) -> Path:
    """
    Convert ENVI format image to GeoTIFF.

    Args:
        envi_path: Path to ENVI data file
        header_path: Path to ENVI header file
        output_path: Path for output GeoTIFF
        compress: Use LZW compression

    Returns:
        Path to created GeoTIFF
    """
    # Parse header
    header = read_envi_header(header_path)

    samples = int(header.get('samples', 0))
    lines = int(header.get('lines', 0))
    bands = int(header.get('bands', 1))
    data_type = int(header.get('data type', 4))
    interleave = header.get('interleave', 'bsq').lower()

    # ENVI data types to numpy dtypes
    dtype_map = {
        1: np.uint8,
        2: np.int16,
        3: np.int32,
        4: np.float32,
        5: np.float64,
        12: np.uint16,
        13: np.uint32,
        14: np.int64,
        15: np.uint64
    }
    dtype = dtype_map.get(data_type, np.float32)

    # Parse map info for georeference
    map_info = header.get('map info', '')
    transform = None
    crs = None

    if map_info:
        parts = [p.strip() for p in map_info.split(',')]
        if len(parts) >= 7:
            # UTM projection
            x_origin = float(parts[3])
            y_origin = float(parts[4])
            x_size = float(parts[5])
            y_size = float(parts[6])

            transform = Affine(x_size, 0, x_origin, 0, -y_size, y_origin)

            if 'UTM' in parts[0]:
                zone = int(parts[7]) if len(parts) > 7 else 51
                crs = CRS.from_epsg(32600 + zone)  # WGS 84 UTM Northern Hemisphere

    # Read ENVI data
    print(f"Reading ENVI file: {envi_path}")
    print(f"  Size: {samples} x {lines}, {bands} bands, dtype: {dtype}")

    data = np.fromfile(envi_path, dtype=dtype)

    if interleave == 'bip':
        data = data.reshape((lines, samples, bands))
        data = np.transpose(data, (2, 0, 1))  # (bands, lines, samples)
    elif interleave == 'bil':
        data = data.reshape((lines, bands, samples))
        data = np.transpose(data, (1, 0, 2))
    else:  # bsq
        data = data.reshape((bands, lines, samples))

    # Write GeoTIFF
    profile = {
        'driver': 'GTiff',
        'dtype': data.dtype,
        'width': samples,
        'height': lines,
        'count': bands,
        'crs': crs,
        'transform': transform,
        'compress': 'lzw' if compress else None,
        'tiled': True,
        'blockxsize': 256,
        'blockysize': 256
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Writing GeoTIFF: {output_path}")
    with rasterio.open(output_path, 'w', **profile) as dst:
        for i in range(bands):
            dst.write(data[i], i + 1)

    print(f"Conversion complete: {output_path}")
    return output_path


def create_training_tiles(
    image_path: Path,
    mask_path: Path,
    output_dir: Path,
    tile_size: int = 256,
    stride: int = 128,
    min_valid_ratio: float = 0.1,
    class_balance: bool = True,
    target_samples_per_class: int = 500
) -> Dict:
    """
    Create training tiles from image and mask.

    Args:
        image_path: Path to input image
        mask_path: Path to classification mask
        output_dir: Output directory for tiles
        tile_size: Size of tiles
        stride: Stride between tiles
        min_valid_ratio: Minimum ratio of valid (non-background) pixels
        class_balance: Balance samples across classes
        target_samples_per_class: Target number of samples per class

    Returns:
        Dictionary with statistics
    """
    output_dir = Path(output_dir)
    images_dir = output_dir / 'images'
    labels_dir = output_dir / 'labels'
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        'total_tiles': 0,
        'valid_tiles': 0,
        'class_counts': {},
        'tiles_per_class': {i: 0 for i in range(5)}
    }

    with rasterio.open(image_path) as img_src, rasterio.open(mask_path) as mask_src:
        height = img_src.height
        width = img_src.width
        img_profile = img_src.profile.copy()
        mask_profile = mask_src.profile.copy()

        # Collect tiles with their class distributions
        candidate_tiles = []

        print("Scanning image for valid tiles...")
        for y in tqdm(range(0, height - tile_size + 1, stride)):
            for x in range(0, width - tile_size + 1, stride):
                window = Window(x, y, tile_size, tile_size)

                # Read mask tile
                mask_tile = mask_src.read(1, window=window)

                # Check valid ratio
                non_background = np.sum(mask_tile > 0)
                valid_ratio = non_background / (tile_size * tile_size)

                if valid_ratio >= min_valid_ratio:
                    # Get class distribution
                    unique, counts = np.unique(mask_tile, return_counts=True)
                    class_dist = dict(zip(unique.astype(int), counts.astype(int)))

                    # Find dominant class (excluding background)
                    non_bg_classes = {k: v for k, v in class_dist.items() if k > 0}
                    if non_bg_classes:
                        dominant_class = max(non_bg_classes, key=non_bg_classes.get)
                    else:
                        dominant_class = 0

                    candidate_tiles.append({
                        'x': x,
                        'y': y,
                        'valid_ratio': valid_ratio,
                        'class_dist': class_dist,
                        'dominant_class': dominant_class
                    })

        stats['total_tiles'] = len(candidate_tiles)
        print(f"Found {len(candidate_tiles)} valid tiles")

        # Balance classes if requested
        if class_balance:
            selected_tiles = balance_tiles(candidate_tiles, target_samples_per_class)
        else:
            selected_tiles = candidate_tiles

        print(f"Extracting {len(selected_tiles)} tiles...")

        # Update profiles for tiles
        img_profile.update(
            width=tile_size,
            height=tile_size,
            compress='lzw'
        )
        mask_profile.update(
            width=tile_size,
            height=tile_size,
            count=1,
            dtype='uint8',
            compress='lzw'
        )

        # Extract selected tiles
        for i, tile_info in enumerate(tqdm(selected_tiles)):
            x, y = tile_info['x'], tile_info['y']
            window = Window(x, y, tile_size, tile_size)

            # Read image tile
            img_tile = img_src.read(window=window)

            # Read mask tile
            mask_tile = mask_src.read(1, window=window)

            # Save tiles
            tile_name = f"tile_{i:06d}.tif"

            # Update transform for this tile
            tile_transform = rasterio.windows.transform(window, img_src.transform)
            img_profile['transform'] = tile_transform
            mask_profile['transform'] = tile_transform

            with rasterio.open(images_dir / tile_name, 'w', **img_profile) as dst:
                dst.write(img_tile)

            with rasterio.open(labels_dir / tile_name, 'w', **mask_profile) as dst:
                dst.write(mask_tile, 1)

            # Update stats
            for cls, count in tile_info['class_dist'].items():
                if cls not in stats['class_counts']:
                    stats['class_counts'][cls] = 0
                stats['class_counts'][cls] += count

            stats['tiles_per_class'][tile_info['dominant_class']] += 1

        stats['valid_tiles'] = len(selected_tiles)

    # Save statistics
    with open(output_dir / 'tile_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"\nTile extraction complete:")
    print(f"  Total tiles: {stats['valid_tiles']}")
    print(f"  Tiles per class: {stats['tiles_per_class']}")

    return stats


def balance_tiles(
    tiles: List[Dict],
    target_per_class: int
) -> List[Dict]:
    """Balance tiles across classes"""
    from collections import defaultdict

    # Group tiles by dominant class
    class_tiles = defaultdict(list)
    for tile in tiles:
        class_tiles[tile['dominant_class']].append(tile)

    selected = []

    for cls, cls_tiles in class_tiles.items():
        if len(cls_tiles) <= target_per_class:
            selected.extend(cls_tiles)
        else:
            # Sort by valid ratio and take top samples
            cls_tiles.sort(key=lambda x: x['valid_ratio'], reverse=True)
            selected.extend(cls_tiles[:target_per_class])

    return selected


def split_dataset(
    dataset_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
):
    """
    Split dataset into train/val/test sets.

    Creates symbolic links or copies files to train/, val/, test/ subdirectories.
    """
    np.random.seed(seed)

    images_dir = dataset_dir / 'images'
    labels_dir = dataset_dir / 'labels'

    # Get all tile files
    image_files = sorted(list(images_dir.glob('*.tif')))

    # Shuffle
    indices = np.random.permutation(len(image_files))

    # Calculate split sizes
    n_train = int(len(indices) * train_ratio)
    n_val = int(len(indices) * val_ratio)

    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]

    splits = {
        'train': train_indices,
        'val': val_indices,
        'test': test_indices
    }

    # Create split directories and copy/link files
    for split_name, split_indices in splits.items():
        split_images_dir = dataset_dir / split_name / 'images'
        split_labels_dir = dataset_dir / split_name / 'labels'
        split_images_dir.mkdir(parents=True, exist_ok=True)
        split_labels_dir.mkdir(parents=True, exist_ok=True)

        for idx in split_indices:
            img_file = image_files[idx]
            label_file = labels_dir / img_file.name

            # Create symbolic links (or copy for Windows)
            try:
                (split_images_dir / img_file.name).symlink_to(img_file.absolute())
                (split_labels_dir / label_file.name).symlink_to(label_file.absolute())
            except OSError:
                # Fall back to copying
                shutil.copy2(img_file, split_images_dir / img_file.name)
                shutil.copy2(label_file, split_labels_dir / label_file.name)

    # Save split info
    split_info = {
        'train': [str(image_files[i].name) for i in train_indices],
        'val': [str(image_files[i].name) for i in val_indices],
        'test': [str(image_files[i].name) for i in test_indices],
        'stats': {
            'total': len(image_files),
            'train': len(train_indices),
            'val': len(val_indices),
            'test': len(test_indices)
        }
    }

    with open(dataset_dir / 'split_info.json', 'w') as f:
        json.dump(split_info, f, indent=2)

    print(f"Dataset split complete:")
    print(f"  Train: {len(train_indices)}")
    print(f"  Val: {len(val_indices)}")
    print(f"  Test: {len(test_indices)}")


def create_sample_annotation_template(
    image_path: Path,
    output_dir: Path,
    num_regions: int = 10,
    region_size: int = 1000
):
    """
    Create sample regions for manual annotation.
    Selects diverse regions from the image for labeling.

    Args:
        image_path: Path to input image
        output_dir: Output directory
        num_regions: Number of sample regions to create
        region_size: Size of each region in pixels
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with rasterio.open(image_path) as src:
        height, width = src.height, src.width
        profile = src.profile.copy()

        # Generate grid of potential regions
        grid_h = height // region_size
        grid_w = width // region_size

        # Select diverse regions using variance of pixel values
        print("Selecting diverse regions for annotation...")
        region_scores = []

        for i in range(grid_h):
            for j in range(grid_w):
                y = i * region_size
                x = j * region_size

                window = Window(x, y, region_size, region_size)
                data = src.read([1, 2, 3], window=window)  # RGB bands

                # Score by variance (more varied = more interesting)
                score = np.var(data)
                region_scores.append((score, x, y))

        # Sort by score and select top regions
        region_scores.sort(reverse=True)
        selected_regions = []

        # Spread selection across variance spectrum
        step = len(region_scores) // num_regions
        for i in range(num_regions):
            idx = min(i * step, len(region_scores) - 1)
            selected_regions.append(region_scores[idx])

        # Extract and save selected regions
        profile.update(
            width=region_size,
            height=region_size,
            compress='lzw'
        )

        regions_info = []
        for i, (score, x, y) in enumerate(selected_regions):
            window = Window(x, y, region_size, region_size)
            data = src.read(window=window)

            region_name = f"region_{i:03d}.tif"
            region_path = output_dir / region_name

            # Update transform
            region_transform = rasterio.windows.transform(window, src.transform)
            profile['transform'] = region_transform

            with rasterio.open(region_path, 'w', **profile) as dst:
                dst.write(data)

            regions_info.append({
                'name': region_name,
                'x': int(x),
                'y': int(y),
                'width': region_size,
                'height': region_size,
                'variance_score': float(score)
            })

        # Save regions info
        with open(output_dir / 'regions_info.json', 'w') as f:
            json.dump(regions_info, f, indent=2)

        # Create empty label templates
        labels_dir = output_dir / 'labels'
        labels_dir.mkdir(exist_ok=True)

        label_profile = profile.copy()
        label_profile.update(count=1, dtype='uint8')

        for info in regions_info:
            label_name = info['name'].replace('.tif', '_label.tif')
            label_path = labels_dir / label_name

            # Create empty label (all zeros = background)
            empty_label = np.zeros((region_size, region_size), dtype=np.uint8)

            with rasterio.open(label_path, 'w', **label_profile) as dst:
                dst.write(empty_label, 1)

    print(f"\nCreated {num_regions} sample regions in {output_dir}")
    print("Label these regions in ArcGIS Pro using the following class values:")
    print("  0: Background (pervious surfaces)")
    print("  1: Building")
    print("  2: Road")
    print("  3: Parking Lot")
    print("  4: Plaza")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Data Preprocessing Tools')
    subparsers = parser.add_subparsers(dest='command')

    # ENVI to GeoTIFF
    envi_parser = subparsers.add_parser('envi2tif', help='Convert ENVI to GeoTIFF')
    envi_parser.add_argument('envi_path', type=str, help='ENVI data file')
    envi_parser.add_argument('header_path', type=str, help='ENVI header file')
    envi_parser.add_argument('output_path', type=str, help='Output GeoTIFF')

    # Create tiles
    tile_parser = subparsers.add_parser('tiles', help='Create training tiles')
    tile_parser.add_argument('image_path', type=str, help='Input image')
    tile_parser.add_argument('mask_path', type=str, help='Classification mask')
    tile_parser.add_argument('output_dir', type=str, help='Output directory')
    tile_parser.add_argument('--tile_size', type=int, default=256)
    tile_parser.add_argument('--stride', type=int, default=128)

    # Split dataset
    split_parser = subparsers.add_parser('split', help='Split dataset')
    split_parser.add_argument('dataset_dir', type=str, help='Dataset directory')
    split_parser.add_argument('--train', type=float, default=0.7)
    split_parser.add_argument('--val', type=float, default=0.15)
    split_parser.add_argument('--test', type=float, default=0.15)

    args = parser.parse_args()

    if args.command == 'envi2tif':
        envi_to_geotiff(
            Path(args.envi_path),
            Path(args.header_path),
            Path(args.output_path)
        )
    elif args.command == 'tiles':
        create_training_tiles(
            Path(args.image_path),
            Path(args.mask_path),
            Path(args.output_dir),
            tile_size=args.tile_size,
            stride=args.stride
        )
    elif args.command == 'split':
        split_dataset(
            Path(args.dataset_dir),
            train_ratio=args.train,
            val_ratio=args.val,
            test_ratio=args.test
        )
    else:
        parser.print_help()
