"""
Train a 3D U-Net for MRI super-resolution.

Loads sampled subjects from data/splits, creates LR/HR pairs, trains on 70%
of subjects, validates on 30%, and saves model weights + training log.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import zoom
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset, random_split


class SRDataset(Dataset):
    """Dataset of LR/HR MRI volume pairs."""

    def __init__(self, manifest: pd.DataFrame, factor: float = 2.0, patch_size: tuple = (64, 64, 16), transform=None):
        """
        Args:
            manifest: DataFrame with 'nifti_path' and 'modality' columns
            factor: Downsampling factor for creating LR volumes
            patch_size: (H, W, D) dimensions to crop each volume to for consistent training
            transform: Optional transforms to apply
        """
        self.manifest = manifest.reset_index(drop=True)
        self.factor = factor
        self.patch_size = patch_size
        self.transform = transform

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.manifest.iloc[idx]
        nifti_path = Path(row["nifti_path"])
        
        try:
            # Load high-resolution volume
            img = nib.as_closest_canonical(nib.load(str(nifti_path)))
            hr_volume = img.get_fdata(dtype=np.float32)
            
            # Center-crop to patch size to ensure consistent dimensions
            hr_volume = self._center_crop(hr_volume, self.patch_size)
            
            # Create low-resolution version
            target_shape = tuple(max(1, int(round(dim / self.factor))) for dim in hr_volume.shape)
            zoom_factors = tuple(target / dim for target, dim in zip(target_shape, hr_volume.shape))
            lr_volume = zoom(hr_volume, zoom_factors, order=1, mode="nearest")
            
            # Ensure shapes match
            if lr_volume.shape != target_shape:
                lr_volume = self._match_shape(lr_volume, target_shape)
            
            # Normalize to [0, 1]
            hr_norm = self._normalize(hr_volume)
            lr_norm = self._normalize(lr_volume)
            
            # Convert to tensors
            hr_tensor = torch.from_numpy(hr_norm).unsqueeze(0).float()  # (1, D, H, W)
            lr_tensor = torch.from_numpy(lr_norm).unsqueeze(0).float()  # (1, d, h, w)
            
            return lr_tensor, hr_tensor
        except Exception as e:
            print(f"[!] Error loading {nifti_path}: {e}")
            # Return dummy pair on error
            dummy_shape = (1, *self.patch_size)
            return torch.randn(*dummy_shape), torch.randn(*dummy_shape)

    @staticmethod
    def _normalize(volume: np.ndarray) -> np.ndarray:
        """Normalize volume to [0, 1]."""
        vol = volume.astype(np.float32)
        v_min = vol.min()
        v_max = vol.max()
        if v_max - v_min > 0:
            return (vol - v_min) / (v_max - v_min)
        return np.zeros_like(vol)

    @staticmethod
    def _center_crop(volume: np.ndarray, target_shape: tuple) -> np.ndarray:
        """Center-crop a 3D volume to target shape."""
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
                # If smaller than target, pad with zeros
                pad_before = (target - current) // 2
                pad_after = target - current - pad_before
                pads = [(0, 0), (0, 0), (0, 0)]
                pads[axis] = (pad_before, pad_after)
                result = np.pad(result, pads, mode="constant")
        return result

    @staticmethod
    def _match_shape(volume: np.ndarray, target_shape: tuple) -> np.ndarray:
        """Center-crop or pad a 3D volume to exact shape."""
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


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train one epoch."""
    model.train()
    total_loss = 0.0
    
    for batch_idx, (lr_batch, hr_batch) in enumerate(train_loader):
        lr_batch = lr_batch.to(device)
        hr_batch = hr_batch.to(device)
        
        # Forward pass
        output = model(lr_batch)
        
        # Resize output to match HR shape if needed
        if output.shape != hr_batch.shape:
            output = F.interpolate(output, size=hr_batch.shape[2:], mode='trilinear', align_corners=False)
        
        loss = criterion(output, hr_batch)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        if (batch_idx + 1) % 5 == 0:
            print(f"  Batch {batch_idx + 1}/{len(train_loader)}: loss={loss.item():.6f}")
    
    avg_loss = total_loss / len(train_loader)
    return avg_loss


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Validate one epoch."""
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for lr_batch, hr_batch in val_loader:
            lr_batch = lr_batch.to(device)
            hr_batch = hr_batch.to(device)
            
            output = model(lr_batch)
            
            if output.shape != hr_batch.shape:
                output = F.interpolate(output, size=hr_batch.shape[2:], mode='trilinear', align_corners=False)
            
            loss = criterion(output, hr_batch)
            total_loss += loss.item()
    
    avg_loss = total_loss / len(val_loader)
    return avg_loss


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
    parser = argparse.ArgumentParser(description="Train 3D U-Net for MRI super-resolution.")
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
        help="Directory to save trained models.",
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
        help="Modality to train on.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size for training.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Learning rate.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for training (cuda or cpu).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load manifest
    manifest = load_sample_manifest(args.manifest_dir)
    if args.modality != "all":
        manifest = manifest[manifest["modality"].str.lower() == args.modality].copy()
    
    print(f"Loaded {len(manifest)} subjects for modality={args.modality}")
    
    # Create dataset
    dataset = SRDataset(manifest, factor=args.factor)
    
    # Split into train/val
    train_size = int(0.7 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    print(f"Train: {train_size} subjects, Val: {val_size} subjects")
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Create model
    model = UNet3D(in_channels=1, out_channels=1, init_features=32).to(device)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training loop
    train_losses = []
    val_losses = []
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = validate(model, val_loader, criterion, device)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        print(f"  Train Loss: {train_loss:.6f}")
        print(f"  Val Loss:   {val_loss:.6f}")
    
    # Save model
    modality_tag = args.modality if args.modality != "all" else "all"
    model_path = args.models_dir / f"unet_sr_x{int(args.factor)}_{modality_tag}.pth"
    torch.save(model.state_dict(), str(model_path))
    print(f"\nSaved model: {model_path}")
    
    # Save training log
    log_path = args.models_dir / f"training_log_x{int(args.factor)}_{modality_tag}.json"
    log_data = {
        "modality": modality_tag,
        "factor": args.factor,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "train_subjects": train_size,
        "val_subjects": val_size,
        "final_train_loss": float(train_losses[-1]),
        "final_val_loss": float(val_losses[-1]),
        "train_losses": [float(x) for x in train_losses],
        "val_losses": [float(x) for x in val_losses],
    }
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2)
    print(f"Saved training log: {log_path}")


if __name__ == "__main__":
    main()
