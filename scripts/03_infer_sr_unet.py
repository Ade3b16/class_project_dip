"""
Run inference with trained 3D U-Net and compute SR metrics.

Loads a trained U-Net model, runs inference on all subjects, and computes
the same evaluation metrics as the baseline methods for direct comparison.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import zoom, laplace
from skimage.filters import threshold_otsu
from skimage.metrics import peak_signal_noise_ratio, structural_similarity, normalized_root_mse
from skimage.transform import resize


# Define the UNet3D model here to avoid import issues
class UNet3D(nn.Module):
    """3D U-Net for volumetric super-resolution."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1, init_features: int = 32):
        super().__init__()
        features = init_features
        
        # Encoder
        self.enc1 = self._block(in_channels, features)
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)
        
        self.enc2 = self._block(features, features * 2)
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)
        
        self.enc3 = self._block(features * 2, features * 4)
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)
        
        # Bottleneck
        self.bottleneck = self._block(features * 4, features * 8)
        
        # Decoder
        self.upconv3 = nn.ConvTranspose3d(features * 8, features * 4, kernel_size=2, stride=2)
        self.dec3 = self._block(features * 8, features * 4)
        
        self.upconv2 = nn.ConvTranspose3d(features * 4, features * 2, kernel_size=2, stride=2)
        self.dec2 = self._block(features * 4, features * 2)
        
        self.upconv1 = nn.ConvTranspose3d(features * 2, features, kernel_size=2, stride=2)
        self.dec1 = self._block(features * 2, features)
        
        # Output
        self.final_conv = nn.Conv3d(features, out_channels, kernel_size=1)

    @staticmethod
    def _block(in_channels: int, out_channels: int) -> nn.Sequential:
        """Convolutional block: Conv3d -> BatchNorm -> ReLU (x2)."""
        return nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with skip connections."""
        # Encoder
        enc1 = self.enc1(x)
        x = self.pool1(enc1)
        
        enc2 = self.enc2(x)
        x = self.pool2(enc2)
        
        enc3 = self.enc3(x)
        x = self.pool3(enc3)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder with skip connections
        x = self.upconv3(x)
        x = torch.cat([x, enc3], dim=1)
        x = self.dec3(x)
        
        x = self.upconv2(x)
        x = torch.cat([x, enc2], dim=1)
        x = self.dec2(x)
        
        x = self.upconv1(x)
        x = torch.cat([x, enc1], dim=1)
        x = self.dec1(x)
        
        # Output
        x = self.final_conv(x)
        return x


def canonical_image(path: Path) -> nib.Nifti1Image:
    """Load a NIfTI and convert it to canonical RAS orientation."""
    return nib.as_closest_canonical(nib.load(str(path)))


def downsample_volume(volume: np.ndarray, factor: float) -> np.ndarray:
    """Create a low-resolution version of the full 3D volume."""
    factor = float(factor)
    target_shape = tuple(max(1, int(round(dim / factor))) for dim in volume.shape)
    zoom_factors = tuple(target / dim for target, dim in zip(target_shape, volume.shape))
    low_res = zoom(volume, zoom_factors, order=1, mode="nearest")
    return low_res


def match_shape(volume: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    """Center-crop or pad a 3D volume to exact target shape."""
    result = volume
    for axis, target in enumerate(target_shape):
        current = result.shape[axis]
        if current == target:
            continue
        if current > target:
            start = (current - target) // 2
            end = start + target
            slices = [slice(None)] * 3
            slices[axis] = slice(start, end)
            result = result[tuple(slices)]
        else:
            pad_before = (target - current) // 2
            pad_after = target - current - pad_before
            pads = [(0, 0), (0, 0), (0, 0)]
            pads[axis] = (pad_before, pad_after)
            result = np.pad(result, pads, mode="constant")
    return result


def find_brain_mask(subject_id: str, modality: str) -> Path | None:
    """Locate the brain mask for a given subject and modality."""
    mask_root = Path(__file__).resolve().parent.parent.parent / "mri masks" / "mri masks"
    if not mask_root.exists():
        return None
    
    if not subject_id.startswith("sub-"):
        subject_id = f"sub-{subject_id}"
    
    subject_dir = mask_root / subject_id
    if not subject_dir.exists():
        return None
    
    modality_lower = modality.lower()
    for mask_dir in sorted(subject_dir.glob(f"*tag-{modality_lower}*")):
        mask_file = mask_dir / "mask.nii.gz"
        if mask_file.exists():
            return mask_file
    
    return None


def load_mask(mask_path: Path) -> np.ndarray | None:
    """Load a NIfTI brain mask and convert to canonical RAS orientation."""
    try:
        mask_img = nib.as_closest_canonical(nib.load(str(mask_path)))
        mask_data = mask_img.get_fdata(dtype=np.float32)
        return (mask_data > 0.5).astype(np.float32)
    except Exception:
        return None


def normalize_to_unit_range(image: np.ndarray) -> np.ndarray:
    """Normalize an image to [0, 1]."""
    image = image.astype(np.float32)
    min_value = float(np.min(image))
    max_value = float(np.max(image))
    if max_value - min_value <= 0:
        return np.zeros_like(image, dtype=np.float32)
    return (image - min_value) / (max_value - min_value)


def center_slice(volume: np.ndarray) -> np.ndarray:
    """Return the middle axial slice from a 3D volume."""
    return volume[:, :, volume.shape[2] // 2]


def compute_sharpness(image_2d: np.ndarray) -> float:
    """Use Laplacian variance as a sharpness proxy."""
    return float(np.var(laplace(image_2d)))


def compute_cnr(image_2d: np.ndarray, brain_mask_2d: np.ndarray | None = None) -> float:
    """Estimate contrast-to-noise ratio using brain mask or Otsu fallback."""
    image_2d = image_2d.astype(np.float32)
    if np.allclose(image_2d.max(), image_2d.min()):
        return float("nan")
    
    if brain_mask_2d is not None:
        brain_mask_2d = brain_mask_2d.astype(bool)
        if brain_mask_2d.sum() < 10:
            return float("nan")
        fg_mask = brain_mask_2d
        bg_mask = ~brain_mask_2d
    else:
        try:
            threshold = threshold_otsu(image_2d)
        except ValueError:
            return float("nan")
        fg_mask = image_2d > threshold
        bg_mask = image_2d <= threshold
    
    if fg_mask.sum() < 10 or bg_mask.sum() < 10:
        return float("nan")
    
    fg_values = image_2d[fg_mask]
    bg_values = image_2d[bg_mask]
    
    fg_mean = float(np.mean(fg_values))
    bg_mean = float(np.mean(bg_values))
    
    bg_median = float(np.median(bg_values))
    bg_mad = float(np.median(np.abs(bg_values - bg_median)))
    bg_sigma = 1.4826 * bg_mad
    
    if bg_sigma <= 0:
        bg_sigma = float(np.std(bg_values))
    if bg_sigma <= 0:
        return float("nan")
    
    return abs(fg_mean - bg_mean) / bg_sigma


def compute_metrics(
    reference_volume: np.ndarray,
    prediction_volume: np.ndarray,
    brain_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute quality metrics on the central axial slice."""
    reference_slice = normalize_to_unit_range(center_slice(reference_volume))
    prediction_slice = normalize_to_unit_range(center_slice(prediction_volume))
    brain_mask_slice = None
    
    if brain_mask is not None:
        brain_mask_slice = center_slice(brain_mask)
    
    if reference_slice.shape != prediction_slice.shape:
        prediction_slice = resize(
            prediction_slice,
            reference_slice.shape,
            order=1,
            mode="reflect",
            anti_aliasing=False,
            preserve_range=True,
        ).astype(np.float32)
        if brain_mask_slice is not None:
            brain_mask_slice = resize(
                brain_mask_slice,
                reference_slice.shape,
                order=0,
                mode="constant",
                anti_aliasing=False,
                preserve_range=True,
            ).astype(np.float32)
    
    metrics = {
        "psnr": float(peak_signal_noise_ratio(reference_slice, prediction_slice, data_range=1.0)),
        "ssim": float(structural_similarity(reference_slice, prediction_slice, data_range=1.0)),
        "nrmse": float(normalized_root_mse(reference_slice, prediction_slice)),
        "mae": float(np.mean(np.abs(reference_slice - prediction_slice))),
        "cnr": float(compute_cnr(prediction_slice, brain_mask_slice)),
        "sharpness": float(compute_sharpness(prediction_slice)),
    }
    
    if brain_mask_slice is not None and brain_mask_slice.sum() > 0:
        mask_bool = brain_mask_slice > 0.5
        ref_masked = reference_slice[mask_bool]
        pred_masked = prediction_slice[mask_bool]
        if len(ref_masked) > 0 and len(pred_masked) > 0:
            metrics["psnr_masked"] = float(peak_signal_noise_ratio(ref_masked, pred_masked, data_range=1.0))
            metrics["ssim_masked"] = float(structural_similarity(ref_masked, pred_masked, data_range=1.0))
            metrics["mae_masked"] = float(np.mean(np.abs(ref_masked - pred_masked)))
    
    return metrics


def run_inference(
    row: pd.Series,
    model: UNet3D,
    factor: float,
    device: torch.device,
    output_root: Path,
    save_volumes: bool,
    patch_size: tuple = (64, 64, 16),
) -> dict[str, object]:
    """Run inference on one subject."""
    input_path = Path(row["nifti_path"])
    subject_id = str(row.get("full_subject_id", row.get("subject_id", input_path.stem)))
    modality = str(row.get("modality", "unknown"))
    
    img = canonical_image(input_path)
    volume = img.get_fdata(dtype=np.float32)
    original_shape = volume.shape
    
    # Load brain mask for the original resolution
    brain_mask = None
    mask_path = find_brain_mask(subject_id, modality)
    if mask_path:
        brain_mask = load_mask(mask_path)
        if brain_mask is not None and brain_mask.shape != original_shape:
            zoom_factors = tuple(target / source for target, source in zip(original_shape, brain_mask.shape))
            brain_mask = zoom(brain_mask, zoom_factors, order=0) > 0.5
    
    # Resize volume to patch size for inference
    zoom_to_patch = tuple(p / o for p, o in zip(patch_size, original_shape))
    volume_resized = zoom(volume, zoom_to_patch, order=1, mode="nearest")
    volume_resized = normalize_to_unit_range(volume_resized)
    
    # Downsample for LR input
    target_shape = tuple(max(1, int(round(dim / factor))) for dim in volume_resized.shape)
    zoom_factors = tuple(target / dim for target, dim in zip(target_shape, volume_resized.shape))
    lr_volume = zoom(volume_resized, zoom_factors, order=1, mode="nearest")
    lr_norm = normalize_to_unit_range(lr_volume)
    
    # Prepare tensor (1, 1, D, H, W)
    lr_tensor = torch.from_numpy(lr_norm).unsqueeze(0).unsqueeze(0).float().to(device)
    
    # Run inference
    with torch.no_grad():
        sr_output = model(lr_tensor)
    
    sr_volume_resized = sr_output.squeeze(0).squeeze(0).cpu().numpy()  # (d, h, w)
    
    # Resize back to original resolution
    zoom_back = tuple(o / p for p, o in zip(patch_size, original_shape))
    sr_volume = zoom(sr_volume_resized, zoom_back, order=1, mode="nearest")
    sr_volume = match_shape(sr_volume, original_shape)
    
    # Denormalize to original scale
    sr_volume = sr_volume * (volume.max() - volume.min()) + volume.min()
    
    # Save if requested
    if save_volumes:
        modality_dir = output_root / modality.lower()
        sr_dir = modality_dir / f"x{int(factor)}" / "unet"
        sr_dir.mkdir(parents=True, exist_ok=True)
        
        sr_path = sr_dir / f"{subject_id}_unet_x{int(factor)}.nii.gz"
        try:
            header = img.header.copy()
            header.set_data_dtype(np.float32)
            out_img = nib.Nifti1Image(sr_volume.astype(np.float32), img.affine, header)
            nib.save(out_img, str(sr_path))
        except OSError as exc:
            print(f"[!] Could not save {sr_path.name}: {exc}")
    else:
        sr_path = ""
    
    # Compute metrics on original resolution
    metrics = compute_metrics(volume, sr_volume, brain_mask)
    
    return {
        "subject_id": subject_id,
        "modality": modality,
        "factor": factor,
        "method": "unet_sr",
        "input_path": str(input_path),
        "output_path": str(sr_path),
        "shape": "x".join(map(str, sr_volume.shape)),
        **metrics,
    }


def load_sample_manifest(manifest_dir: Path) -> pd.DataFrame:
    """Load sampled dataset manifest."""
    csv_files = sorted(manifest_dir.glob("sampled_*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No sampled_*.csv files found in {manifest_dir}")
    
    frames = []
    for csv_file in csv_files:
        frame = pd.read_csv(csv_file)
        if "modality" not in frame.columns:
            frame["modality"] = csv_file.stem.replace("sampled_", "")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with trained 3D U-Net SR model.")
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "splits",
        help="Directory containing sampled_*.csv manifests.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models",
        help="Directory where trained models are saved.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "learned",
        help="Directory where inference outputs will be written.",
    )
    parser.add_argument(
        "--factor",
        type=float,
        default=2.0,
        help="Downsampling factor.",
    )
    parser.add_argument(
        "--modality",
        type=str,
        default="all",
        choices=["all", "t1w", "t2w", "flair"],
        help="Limit to one modality.",
    )
    parser.add_argument(
        "--save-volumes",
        action="store_true",
        help="Save SR volumes to disk.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for inference (cuda or cpu).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load manifest
    manifest = load_sample_manifest(args.manifest_dir)
    if args.modality != "all":
        manifest = manifest[manifest["modality"].str.lower() == args.modality].copy()
    
    print(f"Loaded {len(manifest)} subjects for modality={args.modality}")
    
    # Load model
    modality_tag = args.modality if args.modality != "all" else "all"
    model_path = args.models_dir / f"unet_sr_x{int(args.factor)}_{modality_tag}.pth"
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model = UNet3D(in_channels=1, out_channels=1, init_features=32).to(device)
    model.load_state_dict(torch.load(str(model_path), map_location=device))
    model.eval()
    print(f"Loaded model: {model_path}")
    
    # Run inference
    rows = []
    for _, row in manifest.iterrows():
        try:
            result = run_inference(row, model, args.factor, device, args.output_dir, args.save_volumes, patch_size=(64, 64, 16))
            rows.append(result)
            print(f"Processed {row.get('subject_id', 'unknown')} [{row.get('modality', 'unknown')}]")
        except Exception as exc:
            print(f"[!] Failed for {row.get('subject_id', 'unknown')}: {exc}")
    
    if not rows:
        print("No inference outputs were created.")
        return
    
    # Save metrics
    summary = pd.DataFrame(rows)
    summary_path = args.output_dir / f"unet_metrics_{modality_tag}_x{int(args.factor)}.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved metrics: {summary_path}")
    
    # Print aggregate
    print("\nAggregate metrics:")
    print(summary[["subject_id", "psnr", "ssim", "cnr"]].to_string())


if __name__ == "__main__":
    main()
