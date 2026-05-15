import os
import pandas as pd
import torch
import torch.nn.functional as F
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from core.dataset import DIV2KDataset
from core.metrics import calculate_metrics
from torch.utils.data import DataLoader

def run_baselines():
    # Setup
    SCALE = 4
    results_dir = 'results/2d_baselines'
    os.makedirs(results_dir, exist_ok=True)
    
    dataset = DIV2KDataset('data/DIV2K/HR_valid', scale_factor=SCALE, is_training=False)
    loader = DataLoader(dataset, batch_size=1)
    
    image_data = []

    print(f"Generating baselines for {len(dataset)} images...")

    for i, (lr, hr) in enumerate(loader):
        # 1. Bicubic
        sr_bicubic = F.interpolate(lr, scale_factor=SCALE, mode='bicubic', align_corners=False)
        psnr_bic, ssim_bic = calculate_metrics(sr_bicubic.squeeze(0), hr.squeeze(0))
        
        # 2. Bilinear
        sr_bilinear = F.interpolate(lr, scale_factor=SCALE, mode='bilinear', align_corners=False)
        psnr_bil, ssim_bil = calculate_metrics(sr_bilinear.squeeze(0), hr.squeeze(0))

        # Append rows for each method
        image_data.append({'Image_ID': i, 'Method': 'Bicubic', 'PSNR': psnr_bic, 'SSIM': ssim_bic})
        image_data.append({'Image_ID': i, 'Method': 'Bilinear', 'PSNR': psnr_bil, 'SSIM': ssim_bil})

    # Save to CSV
    df = pd.DataFrame(image_data)
    csv_path = os.path.join(results_dir, '01_baseline_interpolation_results.csv')
    df.to_csv(csv_path, index=False)
    
    # Summary
    summary = df.groupby('Method')[['PSNR', 'SSIM']].agg(['mean', 'std'])
    print("\n--- Summary Statistics ---")
    print(summary)
    print(f"\nFull results saved to {csv_path}")

if __name__ == "__main__":
    run_baselines()