"""
Generate baseline reconstructions for sampled MRI volumes.

Phase 1 baselines:
1. 3D trilinear interpolation from a degraded low-resolution volume.
2. Hybrid slice-wise bicubic interpolation in-plane, followed by linear interpolation along z.

The script reads sampled subject manifests from data/splits, creates a low-resolution
version of each volume, computes the main image-quality metrics, and writes baseline
reconstructions plus manifest and metrics CSV files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from scipy.ndimage import laplace
from skimage.filters import threshold_otsu
from skimage.metrics import peak_signal_noise_ratio, structural_similarity, normalized_root_mse
from skimage.transform import resize


def find_brain_mask(subject_id: str, modality: str) -> Path | None:
    """Locate the brain mask for a given subject and modality.
    
    Looks in the parallel mri masks directory structure:
    ../mri masks/mri masks/sub-XX/dt-neuro-mask.tag-brain.tag-anat.tag-MODALITY.id-XXXXX/mask.nii.gz
    """
    # Navigate from scripts/ to parent (mri research/), then to mri masks
    mask_root = Path(__file__).resolve().parent.parent.parent / "mri masks" / "mri masks"
    if not mask_root.exists():
        return None
    
    # Check for subject directory: normalize subject_id to "sub-XX" format
    if not subject_id.startswith("sub-"):
        subject_id = f"sub-{subject_id}"
    
    subject_dir = mask_root / subject_id
    if not subject_dir.exists():
        return None
    
    # Find first matching mask directory for this modality (lowercase)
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
        return (mask_data > 0.5).astype(np.float32)  # Binarize
    except Exception:
        return None


def canonical_image(path: Path) -> nib.Nifti1Image:
    """Load a NIfTI and convert it to canonical RAS orientation."""
    return nib.as_closest_canonical(nib.load(str(path)))


def match_shape(volume: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    """Center-crop or pad a 3D volume to an exact target shape."""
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


def downsample_volume(volume: np.ndarray, factor: float) -> np.ndarray:
    """Create a low-resolution version of the full 3D volume."""
    factor = float(factor)
    target_shape = tuple(max(1, int(round(dim / factor))) for dim in volume.shape)
    zoom_factors = tuple(target / dim for target, dim in zip(target_shape, volume.shape))
    low_res = zoom(volume, zoom_factors, order=1, mode="nearest")
    return match_shape(low_res, target_shape)


def trilinear_reconstruction(low_res: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    """Upsample a low-resolution 3D volume using trilinear interpolation."""
    zoom_factors = tuple(target / max(1, dim) for target, dim in zip(target_shape, low_res.shape))
    recon = zoom(low_res, zoom_factors, order=1, mode="nearest")
    return match_shape(recon, target_shape)


def bicubic_slice_reconstruction(low_res: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    """Upsample each slice bicubically in-plane, then interpolate along z."""
    target_xy = target_shape[:2]
    bicubic_slices = []
    for z_idx in range(low_res.shape[2]):
        slice_lr = low_res[:, :, z_idx]
        slice_hr = resize(
            slice_lr,
            target_xy,
            order=3,
            mode="reflect",
            anti_aliasing=False,
            preserve_range=True,
        )
        bicubic_slices.append(slice_hr.astype(np.float32))

    stacked = np.stack(bicubic_slices, axis=2)
    if stacked.shape[2] == target_shape[2]:
        return match_shape(stacked, target_shape)

    z_factor = target_shape[2] / max(1, stacked.shape[2])
    recon = zoom(stacked, (1.0, 1.0, z_factor), order=1, mode="nearest")
    return match_shape(recon, target_shape)


def normalize_to_unit_range(image: np.ndarray) -> np.ndarray:
    """Normalize an image to [0, 1] for reference-based metrics."""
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
    """Estimate contrast-to-noise ratio using brain mask (tissue) or Otsu fallback.
    
    If brain_mask_2d is provided, uses it to define foreground (brain tissue) vs.
    background (outside brain). Otherwise falls back to Otsu automatic thresholding.
    CNR = |mean_foreground - mean_background| / sigma_background (robust MAD estimate)
    """
    image_2d = image_2d.astype(np.float32)
    if np.allclose(image_2d.max(), image_2d.min()):
        return float("nan")

    if brain_mask_2d is not None:
        brain_mask_2d = brain_mask_2d.astype(bool)
        if brain_mask_2d.sum() < 10:
            return float("nan")
        # Foreground: inside brain; background: outside brain
        fg_mask = brain_mask_2d
        bg_mask = ~brain_mask_2d
    else:
        # Fallback: Otsu thresholding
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

    # Robust noise estimation using median absolute deviation
    bg_median = float(np.median(bg_values))
    bg_mad = float(np.median(np.abs(bg_values - bg_median)))
    bg_sigma = 1.4826 * bg_mad  # Convert MAD to std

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
    """Compute the main quality metrics on the central axial slice.
    
    If brain_mask is provided, metrics are computed within the masked region for
    more accurate brain-tissue-specific evaluation.
    """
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
                order=0,  # Nearest neighbor for mask
                mode="constant",
                anti_aliasing=False,
                preserve_range=True,
            ).astype(np.float32)

    # If brain mask available, apply it to compute metrics within brain region
    metrics = {
        "psnr": float(peak_signal_noise_ratio(reference_slice, prediction_slice, data_range=1.0)),
        "ssim": float(structural_similarity(reference_slice, prediction_slice, data_range=1.0)),
        "nrmse": float(normalized_root_mse(reference_slice, prediction_slice)),
        "mae": float(np.mean(np.abs(reference_slice - prediction_slice))),
        "cnr": float(compute_cnr(prediction_slice, brain_mask_slice)),
        "sharpness": float(compute_sharpness(prediction_slice)),
    }
    
    # Add brain-masked versions if mask available
    if brain_mask_slice is not None and brain_mask_slice.sum() > 0:
        mask_bool = brain_mask_slice > 0.5
        ref_masked = reference_slice[mask_bool]
        pred_masked = prediction_slice[mask_bool]
        if len(ref_masked) > 0 and len(pred_masked) > 0:
            metrics["psnr_masked"] = float(peak_signal_noise_ratio(ref_masked, pred_masked, data_range=1.0))
            metrics["ssim_masked"] = float(structural_similarity(ref_masked, pred_masked, data_range=1.0))
            metrics["mae_masked"] = float(np.mean(np.abs(ref_masked - pred_masked)))
    
    return metrics


def save_nifti(data: np.ndarray, reference_img: nib.Nifti1Image, output_path: Path) -> None:
    """Save reconstructed data using the reference affine/header."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = reference_img.header.copy()
    header.set_data_dtype(np.float32)
    out_img = nib.Nifti1Image(data.astype(np.float32), reference_img.affine, header)
    nib.save(out_img, str(output_path))


def process_row(
    row: pd.Series,
    factor: float,
    output_root: Path,
    save_volumes: bool,
) -> list[dict[str, object]]:
    """Create baseline outputs and metrics for one subject row."""
    input_path = Path(row["nifti_path"])
    subject_id = str(row.get("full_subject_id", row.get("subject_id", input_path.stem)))
    modality = str(row.get("modality", "unknown"))

    img = canonical_image(input_path)
    volume = img.get_fdata(dtype=np.float32)
    target_shape = volume.shape
    
    # Load brain mask if available
    brain_mask = None
    mask_path = find_brain_mask(subject_id, modality)
    if mask_path:
        brain_mask = load_mask(mask_path)
        if brain_mask is not None:
            print(f"  [Brain Mask] Loaded mask for {subject_id} [{modality}]")
        # Resize mask to match image shape if needed
        if brain_mask is not None and brain_mask.shape != target_shape:
            from scipy.ndimage import zoom as scipy_zoom
            zoom_factors = tuple(target / source for target, source in zip(target_shape, brain_mask.shape))
            brain_mask = scipy_zoom(brain_mask, zoom_factors, order=0) > 0.5

    low_res = downsample_volume(volume, factor)
    tri = trilinear_reconstruction(low_res, target_shape)
    bic = bicubic_slice_reconstruction(low_res, target_shape)

    modality_dir = output_root / modality.lower()
    lr_dir = modality_dir / f"x{int(factor)}" / "lr"
    tri_dir = modality_dir / f"x{int(factor)}" / "trilinear"
    bic_dir = modality_dir / f"x{int(factor)}" / "bicubic_slice"

    lr_path = lr_dir / f"{subject_id}_lr_x{int(factor)}.nii.gz"
    tri_path = tri_dir / f"{subject_id}_trilinear_x{int(factor)}.nii.gz"
    bic_path = bic_dir / f"{subject_id}_bicubic_slice_x{int(factor)}.nii.gz"

    if save_volumes:
        for data, path in ((low_res, lr_path), (tri, tri_path), (bic, bic_path)):
            try:
                save_nifti(data, img, path)
            except OSError as exc:
                print(f"[!] Could not save {path.name}: {exc}")

    tri_metrics = compute_metrics(volume, tri, brain_mask)
    bic_metrics = compute_metrics(volume, bic, brain_mask)

    return [
        {
            "subject_id": subject_id,
            "modality": modality,
            "factor": factor,
            "method": "lr",
            "input_path": str(input_path),
            "output_path": str(lr_path),
            "shape": "x".join(map(str, low_res.shape)),
            "psnr": np.nan,
            "ssim": np.nan,
            "nrmse": np.nan,
            "mae": np.nan,
            "cnr": np.nan,
            "sharpness": np.nan,
        },
        {
            "subject_id": subject_id,
            "modality": modality,
            "factor": factor,
            "method": "trilinear",
            "input_path": str(input_path),
            "output_path": str(tri_path),
            "shape": "x".join(map(str, tri.shape)),
            **tri_metrics,
        },
        {
            "subject_id": subject_id,
            "modality": modality,
            "factor": factor,
            "method": "bicubic_slice",
            "input_path": str(input_path),
            "output_path": str(bic_path),
            "shape": "x".join(map(str, bic.shape)),
            **bic_metrics,
        },
    ]


def load_sample_manifest(manifest_dir: Path) -> pd.DataFrame:
    """Combine all sampled modality CSVs into one manifest."""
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
    parser = argparse.ArgumentParser(description="Generate interpolation baselines for sampled MRI volumes.")
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "splits",
        help="Directory containing sampled_*.csv manifests.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "baselines",
        help="Directory where baseline outputs will be written.",
    )
    parser.add_argument(
        "--factor",
        type=float,
        default=2.0,
        help="Downsampling factor used to create the low-resolution volume.",
    )
    parser.add_argument(
        "--modality",
        type=str,
        default="all",
        choices=["all", "t1w", "t2w", "flair"],
        help="Limit processing to one modality from the sampled manifests.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on the number of rows processed (0 means all rows).",
    )
    parser.add_argument(
        "--save-volumes",
        action="store_true",
        help="Write NIfTI baseline outputs to disk in addition to the metrics CSVs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_sample_manifest(args.manifest_dir)

    if args.modality != "all":
        manifest = manifest[manifest["modality"].str.lower() == args.modality].copy()

    if args.limit and args.limit > 0:
        manifest = manifest.head(args.limit)

    rows = []
    for _, row in manifest.iterrows():
        try:
            rows.extend(process_row(row, args.factor, args.output_dir, args.save_volumes))
            print(f"Processed {row.get('subject_id', 'unknown')} [{row.get('modality', 'unknown')}]")
        except Exception as exc:  # pragma: no cover - CLI feedback path
            print(f"[!] Failed for {row.get('subject_id', 'unknown')}: {exc}")

    if not rows:
        print("No baseline outputs were created.")
        return

    summary = pd.DataFrame(rows)
    modality_tag = args.modality if args.modality != "all" else "all"
    summary_path = args.output_dir / f"baseline_manifest_{modality_tag}_x{int(args.factor)}.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Saved manifest: {summary_path}")

    metrics = summary[summary["method"].isin(["trilinear", "bicubic_slice"])].copy()
    metrics_path = args.output_dir / f"baseline_metrics_{modality_tag}_x{int(args.factor)}.csv"
    metrics.to_csv(metrics_path, index=False)
    print(f"Saved metrics: {metrics_path}")

    if not metrics.empty:
        aggregate = (
            metrics.groupby(["modality", "method"])[["psnr", "ssim", "nrmse", "mae", "cnr", "sharpness"]]
            .agg(["mean", "std"])
            .round(4)
        )
        print("\nAggregate metrics:\n")
        print(aggregate.to_string())


if __name__ == "__main__":
    main()
