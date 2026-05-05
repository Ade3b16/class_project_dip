"""
Compare baseline methods (trilinear, bicubic) vs learned U-Net SR method.

Aggregates metrics across all modalities and methods, produces comparison
statistics and visualization.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np


def main() -> None:
    baselines_dir = Path(__file__).resolve().parent.parent / "results" / "baselines"
    learned_dir = Path(__file__).resolve().parent.parent / "results" / "learned"
    
    # Load all baseline metrics
    baseline_files = sorted(baselines_dir.glob("baseline_metrics_*_x2.csv"))
    baselines = pd.concat([pd.read_csv(f) for f in baseline_files], ignore_index=True)
    
    # Load all U-Net metrics
    unet_files = sorted(learned_dir.glob("unet_metrics_*_x2.csv"))
    unet = pd.concat([pd.read_csv(f) for f in unet_files], ignore_index=True)
    
    # Combine all metrics
    all_metrics = pd.concat([baselines, unet], ignore_index=True)
    
    print("=" * 80)
    print("SUPER-RESOLUTION METHOD COMPARISON (x2 Downsampling Factor)")
    print("=" * 80)
    
    # Compare by modality and method
    for modality in sorted(all_metrics["modality"].unique()):
        print(f"\n{'─' * 80}")
        print(f" {modality.upper()}")
        print(f"{'─' * 80}")
        
        mod_data = all_metrics[all_metrics["modality"] == modality]
        
        print("\n1. PSNR (dB) - Higher is Better")
        print("-" * 80)
        psnr_summary = mod_data.groupby("method")["psnr"].agg(["mean", "std", "min", "max"])
        psnr_summary = psnr_summary.round(3)
        print(psnr_summary.to_string())
        
        print("\n2. SSIM - Higher is Better")
        print("-" * 80)
        ssim_summary = mod_data.groupby("method")["ssim"].agg(["mean", "std", "min", "max"])
        ssim_summary = ssim_summary.round(4)
        print(ssim_summary.to_string())
        
        print("\n3. NRMSE - Lower is Better")
        print("-" * 80)
        nrmse_summary = mod_data.groupby("method")["nrmse"].agg(["mean", "std", "min", "max"])
        nrmse_summary = nrmse_summary.round(4)
        print(nrmse_summary.to_string())
        
        print("\n4. MAE - Lower is Better")
        print("-" * 80)
        mae_summary = mod_data.groupby("method")["mae"].agg(["mean", "std", "min", "max"])
        mae_summary = mae_summary.round(4)
        print(mae_summary.to_string())
        
        print("\n5. CNR (Contrast-to-Noise Ratio) - Higher is Better")
        print("-" * 80)
        cnr_summary = mod_data.groupby("method")["cnr"].agg(["mean", "std", "min", "max"])
        cnr_summary = cnr_summary.round(2)
        print(cnr_summary.to_string())
        
        # Check for masked metrics
        if "psnr_masked" in mod_data.columns:
            print("\n6. PSNR_MASKED (Brain-Masked) - Higher is Better")
            print("-" * 80)
            psnr_masked_summary = mod_data.groupby("method")["psnr_masked"].agg(["mean", "std", "min", "max"])
            psnr_masked_summary = psnr_masked_summary.round(3)
            print(psnr_masked_summary.to_string())
            
            print("\n7. SSIM_MASKED (Brain-Masked) - Higher is Better")
            print("-" * 80)
            ssim_masked_summary = mod_data.groupby("method")["ssim_masked"].agg(["mean", "std", "min", "max"])
            ssim_masked_summary = ssim_masked_summary.round(4)
            print(ssim_masked_summary.to_string())
    
    # Overall comparison
    print(f"\n{'═' * 80}")
    print("OVERALL COMPARISON (All Modalities)")
    print(f"{'═' * 80}")
    
    print("\nPSNR Summary:")
    print(all_metrics.groupby("method")["psnr"].agg(["mean", "std", "count"]).round(3).to_string())
    
    print("\nSSIM Summary:")
    print(all_metrics.groupby("method")["ssim"].agg(["mean", "std", "count"]).round(4).to_string())
    
    # Save comparison to CSV
    comparison_path = Path(__file__).resolve().parent.parent / "results" / "method_comparison_x2.csv"
    all_metrics.to_csv(comparison_path, index=False)
    print(f"\n✓ Saved complete comparison to: {comparison_path}")


if __name__ == "__main__":
    main()
