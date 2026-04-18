"""
Inference module for applying trained models to full images
Supports tiled inference with overlap and multi-scale fusion
"""

import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from tqdm import tqdm
import rasterio
from rasterio.windows import Window
from rasterio.transform import from_bounds
import json


class TiledInference:
    """
    Perform inference on large images using tiled approach.
    Supports overlap and blending for seamless results.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tile_size: int = 256,
        overlap: int = 64,
        batch_size: int = 16,
        device: torch.device = None,
        use_tta: bool = False
    ):
        """
        Args:
            model: Trained PyTorch model
            tile_size: Size of inference tiles
            overlap: Overlap between adjacent tiles
            batch_size: Number of tiles to process at once
            device: Device for inference
            use_tta: Use test-time augmentation
        """
        self.model = model
        self.tile_size = tile_size
        self.overlap = overlap
        self.batch_size = batch_size
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_tta = use_tta

        self.model.to(self.device)
        self.model.eval()

        self.stride = tile_size - overlap

    def predict_image(
        self,
        image_path: Path,
        output_path: Optional[Path] = None,
        return_probs: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Run inference on a full image.

        Args:
            image_path: Path to input image
            output_path: Optional path to save result
            return_probs: Return class probabilities instead of labels

        Returns:
            Predicted class labels (or probabilities if return_probs=True)
        """
        with rasterio.open(image_path) as src:
            height, width = src.height, src.width
            num_bands = src.count
            profile = src.profile.copy()

            # Initialize output arrays
            if return_probs:
                output = np.zeros((5, height, width), dtype=np.float32)  # Assuming 5 classes
            else:
                output = np.zeros((height, width), dtype=np.uint8)
            counts = np.zeros((height, width), dtype=np.float32)

            # Generate tile positions
            positions = self._get_tile_positions(height, width)

            # Process in batches
            for batch_start in tqdm(range(0, len(positions), self.batch_size), desc="Inference"):
                batch_positions = positions[batch_start:batch_start + self.batch_size]
                batch_tiles = []

                # Read tiles
                for y, x in batch_positions:
                    window = Window(x, y, self.tile_size, self.tile_size)
                    tile = src.read(window=window)

                    # Handle edge cases (pad if necessary)
                    if tile.shape[1] < self.tile_size or tile.shape[2] < self.tile_size:
                        padded = np.zeros((num_bands, self.tile_size, self.tile_size), dtype=tile.dtype)
                        padded[:, :tile.shape[1], :tile.shape[2]] = tile
                        tile = padded

                    # Normalize
                    tile = self._normalize(tile)
                    batch_tiles.append(tile)

                # Stack and convert to tensor
                batch_tensor = torch.from_numpy(np.stack(batch_tiles)).to(self.device)

                # Inference
                with torch.no_grad():
                    if self.use_tta:
                        preds = self._tta_predict(batch_tensor)
                    else:
                        preds = self.model(batch_tensor)
                        if isinstance(preds, dict):
                            preds = preds['segmentation']
                        preds = F.softmax(preds, dim=1)

                preds = preds.cpu().numpy()

                # Write predictions back to output
                for i, (y, x) in enumerate(batch_positions):
                    pred = preds[i]

                    # Calculate actual tile size (for edges)
                    actual_h = min(self.tile_size, height - y)
                    actual_w = min(self.tile_size, width - x)

                    # Blending weights (higher in center)
                    weights = self._get_blend_weights(actual_h, actual_w)

                    if return_probs:
                        output[:, y:y+actual_h, x:x+actual_w] += pred[:, :actual_h, :actual_w] * weights
                    else:
                        output[y:y+actual_h, x:x+actual_w] += (pred.argmax(axis=0)[:actual_h, :actual_w] * weights).astype(np.float32)

                    counts[y:y+actual_h, x:x+actual_w] += weights

            # Average overlapping predictions
            counts = np.maximum(counts, 1e-6)
            if return_probs:
                output = output / counts
            else:
                output = (output / counts).astype(np.uint8)

            # Save if output path provided
            if output_path:
                self._save_result(output, profile, output_path, return_probs)

        return output

    def _get_tile_positions(self, height: int, width: int) -> List[Tuple[int, int]]:
        """Generate tile positions for the full image"""
        positions = []
        for y in range(0, height, self.stride):
            for x in range(0, width, self.stride):
                # Adjust for image boundaries
                y = min(y, max(0, height - self.tile_size))
                x = min(x, max(0, width - self.tile_size))
                if (y, x) not in positions:
                    positions.append((y, x))
        return positions

    def _normalize(self, tile: np.ndarray) -> np.ndarray:
        """Normalize tile values"""
        if tile.dtype == np.uint16:
            tile = tile.astype(np.float32) / 65535.0
        elif tile.dtype == np.uint8:
            tile = tile.astype(np.float32) / 255.0
        else:
            tile = tile.astype(np.float32)
        return tile

    def _get_blend_weights(self, height: int, width: int) -> np.ndarray:
        """Generate blending weights (higher in center for smooth transitions)"""
        y_weights = np.ones(height)
        x_weights = np.ones(width)

        # Ramp up/down at edges
        ramp_size = min(self.overlap // 2, height // 4, width // 4)
        if ramp_size > 0:
            ramp = np.linspace(0, 1, ramp_size)
            y_weights[:ramp_size] = ramp
            y_weights[-ramp_size:] = ramp[::-1]
            x_weights[:ramp_size] = ramp
            x_weights[-ramp_size:] = ramp[::-1]

        weights = np.outer(y_weights, x_weights)
        return weights

    def _tta_predict(self, batch: torch.Tensor) -> torch.Tensor:
        """Test-time augmentation with flips"""
        preds = []

        # Original
        out = self.model(batch)
        if isinstance(out, dict):
            out = out['segmentation']
        preds.append(F.softmax(out, dim=1))

        # Horizontal flip
        flipped_h = torch.flip(batch, dims=[3])
        out = self.model(flipped_h)
        if isinstance(out, dict):
            out = out['segmentation']
        preds.append(torch.flip(F.softmax(out, dim=1), dims=[3]))

        # Vertical flip
        flipped_v = torch.flip(batch, dims=[2])
        out = self.model(flipped_v)
        if isinstance(out, dict):
            out = out['segmentation']
        preds.append(torch.flip(F.softmax(out, dim=1), dims=[2]))

        # Both flips
        flipped_hv = torch.flip(batch, dims=[2, 3])
        out = self.model(flipped_hv)
        if isinstance(out, dict):
            out = out['segmentation']
        preds.append(torch.flip(F.softmax(out, dim=1), dims=[2, 3]))

        # Average predictions
        return torch.stack(preds).mean(dim=0)

    def _save_result(
        self,
        output: np.ndarray,
        profile: dict,
        output_path: Path,
        is_prob: bool
    ):
        """Save prediction result as GeoTIFF"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        profile.update(
            count=output.shape[0] if is_prob else 1,
            dtype='float32' if is_prob else 'uint8',
            compress='lzw'
        )

        with rasterio.open(output_path, 'w', **profile) as dst:
            if is_prob:
                for i in range(output.shape[0]):
                    dst.write(output[i], i + 1)
            else:
                dst.write(output, 1)


class MultiScaleInference:
    """
    Inference using multiple scales and fusing results.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        scales: List[float] = [0.75, 1.0, 1.25],
        tile_size: int = 256,
        overlap: int = 64,
        device: torch.device = None
    ):
        self.model = model
        self.scales = scales
        self.tile_size = tile_size
        self.overlap = overlap
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model.to(self.device)
        self.model.eval()

    def predict_image(
        self,
        image_path: Path,
        output_path: Optional[Path] = None
    ) -> np.ndarray:
        """Multi-scale inference on full image"""

        with rasterio.open(image_path) as src:
            image = src.read()
            height, width = src.height, src.width
            profile = src.profile.copy()

        # Normalize
        if image.dtype == np.uint16:
            image = image.astype(np.float32) / 65535.0
        elif image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0

        # Multi-scale predictions
        all_preds = []
        for scale in self.scales:
            scaled_h = int(height * scale)
            scaled_w = int(width * scale)

            # Resize image
            scaled_image = F.interpolate(
                torch.from_numpy(image).unsqueeze(0),
                size=(scaled_h, scaled_w),
                mode='bilinear',
                align_corners=True
            ).squeeze(0).numpy()

            # Run tiled inference at this scale
            inference = TiledInference(
                self.model,
                tile_size=self.tile_size,
                overlap=self.overlap,
                device=self.device
            )

            # Process in memory (create temp file or process directly)
            pred = self._process_scaled(scaled_image, inference)

            # Resize prediction back to original size
            pred_tensor = torch.from_numpy(pred).unsqueeze(0)
            if pred.ndim == 2:
                pred_tensor = pred_tensor.unsqueeze(0).float()
            pred_resized = F.interpolate(
                pred_tensor,
                size=(height, width),
                mode='nearest' if pred.ndim == 2 else 'bilinear'
            ).squeeze().numpy()

            all_preds.append(pred_resized)

        # Average multi-scale predictions
        output = np.stack(all_preds).mean(axis=0).astype(np.uint8)

        # Save if output path provided
        if output_path:
            profile.update(count=1, dtype='uint8', compress='lzw')
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(output, 1)

        return output

    def _process_scaled(self, image: np.ndarray, inference: TiledInference) -> np.ndarray:
        """Process a scaled image"""
        _, height, width = image.shape

        output = np.zeros((height, width), dtype=np.float32)
        counts = np.zeros((height, width), dtype=np.float32)

        stride = inference.stride

        for y in range(0, height, stride):
            for x in range(0, width, stride):
                # Extract tile
                y_end = min(y + inference.tile_size, height)
                x_end = min(x + inference.tile_size, width)

                tile = image[:, y:y_end, x:x_end]

                # Pad if necessary
                if tile.shape[1] < inference.tile_size or tile.shape[2] < inference.tile_size:
                    padded = np.zeros((image.shape[0], inference.tile_size, inference.tile_size), dtype=np.float32)
                    padded[:, :tile.shape[1], :tile.shape[2]] = tile
                    tile = padded

                # Predict
                tile_tensor = torch.from_numpy(tile).unsqueeze(0).to(inference.device)
                with torch.no_grad():
                    pred = inference.model(tile_tensor)
                    if isinstance(pred, dict):
                        pred = pred['segmentation']
                    pred = pred.argmax(dim=1).squeeze().cpu().numpy()

                # Blend
                actual_h = y_end - y
                actual_w = x_end - x
                weights = inference._get_blend_weights(actual_h, actual_w)

                output[y:y_end, x:x_end] += pred[:actual_h, :actual_w] * weights
                counts[y:y_end, x:x_end] += weights

        output = (output / np.maximum(counts, 1e-6)).astype(np.uint8)
        return output


def export_for_arcgis(
    model: torch.nn.Module,
    output_dir: Path,
    model_name: str,
    num_classes: int = 5,
    class_names: List[str] = None,
    tile_size: int = 256
):
    """
    Export model for use with ArcGIS Pro Deep Learning tools.

    Creates:
    - model.pth: PyTorch model weights
    - model_definition.emd: ArcGIS model definition file
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if class_names is None:
        class_names = ['Background', 'Building', 'Road', 'Parking_Lot', 'Plaza']

    # Save model weights
    torch.save(model.state_dict(), output_dir / f"{model_name}.pth")

    # Create EMD file
    emd = {
        "Framework": "PyTorch",
        "ModelConfiguration": "MultiScaleFusionNet",
        "ModelType": "ImageClassifier",
        "ModelFile": f"{model_name}.pth",
        "ImageHeight": tile_size,
        "ImageWidth": tile_size,
        "ImageSpaceUsed": "MAP_SPACE",
        "ExtractBands": [0, 1, 2, 3],
        "Classes": [
            {"Value": i, "Name": name, "Color": [0, 0, 0]}
            for i, name in enumerate(class_names)
        ]
    }

    # Add class colors
    colors = [
        [0, 128, 0],      # Green - Background
        [255, 0, 0],      # Red - Building
        [128, 128, 128],  # Gray - Road
        [255, 165, 0],    # Orange - Parking Lot
        [255, 255, 0]     # Yellow - Plaza
    ]
    for i, color in enumerate(colors):
        if i < len(emd["Classes"]):
            emd["Classes"][i]["Color"] = color

    with open(output_dir / f"{model_name}.emd", 'w') as f:
        json.dump(emd, f, indent=2)

    print(f"Model exported to {output_dir}")
    print(f"  - Weights: {model_name}.pth")
    print(f"  - Definition: {model_name}.emd")


if __name__ == "__main__":
    # Example usage
    print("Inference module loaded successfully")
    print("Usage:")
    print("  inference = TiledInference(model, tile_size=256, overlap=64)")
    print("  result = inference.predict_image('input.tif', 'output.tif')")
