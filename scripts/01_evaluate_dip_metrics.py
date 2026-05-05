import os
import pandas as pd
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from scipy.ndimage import laplace

# Helper functions for DIP metrics
def compute_sharpness(image):
    """Calculate the Tenengrad variance (Laplacian variance) as a proxy for edge sharpness."""
    lap = laplace(image)
    return np.var(lap)

def compute_cnr(image, fg_mask, bg_mask):
    """Contrast to Noise Ratio between brain tissue and background."""
    fg_mean = np.mean(image[fg_mask])
    bg_mean = np.mean(image[bg_mask])
    bg_std = np.std(image[bg_mask])
    
    if bg_std == 0:
        return 0
    return abs(fg_mean - bg_mean) / bg_std

def normalize_to_01(image):
    """Min-Max normalization to [0, 1] range for SSIM and PSNR to be accurate."""
    img_min = image.min()
    img_max = image.max()
    if img_max - img_min == 0:
        return image
    return (image - img_min) / (img_max - img_min)

def center_crop_2d(slice_img, size=200):
    """Ensure exact dimensional match for reference-based metrics (SSIM/PSNR)."""
    x, y = slice_img.shape
    
    # If smaller than crop, pad
    if x < size or y < size:
        pad_x = max(0, size - x)
        pad_y = max(0, size - y)
        slice_img = np.pad(slice_img, ((pad_x//2, pad_x - pad_x//2), (pad_y//2, pad_y - pad_y//2)), mode='constant')
        x, y = slice_img.shape
        
    cx, cy = x // 2, y // 2
    half = size // 2
    return slice_img[cx-half : cx+half, cy-half : cy+half]

if __name__ == "__main__":
    # Project paths
    SCRIPT_DIR = Path(__file__).parent.absolute()
    PROJECT_ROOT = SCRIPT_DIR.parent
    
    output_dir = SCRIPT_DIR / "sample_results"
    output_dir.mkdir(exist_ok=True)
    
    print("Loading data catalogs...")
    labels_csv = PROJECT_ROOT / "nigerian_dataset_labels.csv"
    labels_df = pd.read_csv(labels_csv)
    
    splits_dir = PROJECT_ROOT / "paper2_ksurf_enhancement" / "data_splits"
    raw_df = pd.read_csv(splits_dir / "arm2_qc_filtered_inventory.csv")
    enh_df = pd.read_csv(PROJECT_ROOT / "paper2_ksurf_enhancement" / "arm3_SynthSR_enhanced_inventory.csv")
    
    # Standardize column naming for merge
    raw_df = raw_df[['subject_id', 'nifti_path']].rename(columns={'nifti_path': 'raw_path'})
    enh_df = enh_df[['subject_id', 'nifti_path']].rename(columns={'nifti_path': 'enh_path'})
    
    # Clean the trial suffixes off the subject_idx mappings
    raw_df['base_subject_id'] = raw_df['subject_id'].apply(lambda x: x.split('.')[0])
    enh_df['base_subject_id'] = enh_df['subject_id'].apply(lambda x: x.split('.')[0])
    
    # Merge into pairs pointing to the same base subject
    pairs_df = pd.merge(raw_df, enh_df, on='subject_id', suffixes=('_raw', '_enh'))
    master_df = pd.merge(pairs_df, labels_df[['subject_id', 'diagnosis_binary', 'diagnosis']], left_on='base_subject_id_raw', right_on='subject_id')
    master_df = master_df.drop_duplicates(subset=['raw_path'])
    
    # Extract the modality from the file path
    def extract_modality(path):
        if 't1w' in path.lower(): return 'T1'
        if 'flair' in path.lower() or 't2' in path.lower(): return 'FLAIR'
        return 'Other'
        
    master_df['modality'] = master_df['raw_path'].apply(extract_modality)
    
    print(f"Total overlapping valid subjects: {len(master_df)}")
    
    # We want to sample T1 and FLAIR separately to explicitly understand the effect
    t1_samples = master_df[master_df['modality'] == 'T1'].drop_duplicates(subset=['base_subject_id_raw']).head(3)
    flair_samples = master_df[master_df['modality'] == 'FLAIR'].drop_duplicates(subset=['base_subject_id_raw']).head(3)
    target_samples = pd.concat([t1_samples, flair_samples])
    
    print(f"\nEvaluating Digital Image Processing Metrics for {len(target_samples)} Subjects:")
    results = []

    for idx, row in target_samples.iterrows():
        subj_id = row['subject_id_x']
        diagnosis = row['diagnosis']
        modality = row['modality']
        print(f"  -> Processing Case: {subj_id} ({diagnosis}) - {modality}")
        
        try:
            # Load raw and enhanced niftis and FORCE orientation to RAS (Axial standard)
            # This prevents us from randomly comparing coronal vs sagittal noise
            raw_img = nib.as_closest_canonical(nib.load(row['raw_path']))
            enh_img = nib.as_closest_canonical(nib.load(row['enh_path']))
            
            raw_nii = raw_img.get_fdata().astype(float)
            enh_nii = enh_img.get_fdata().astype(float)
            
            # Pick the middle axial slice
            z_mid_raw = raw_nii.shape[2] // 2
            z_mid_enh = enh_nii.shape[2] // 2
            
            slice_raw = raw_nii[:, :, z_mid_raw]
            slice_enh = enh_nii[:, :, z_mid_enh]
            
            # Standardize crop size for metrics comparison (256x256 bounding box)
            slice_raw_c = center_crop_2d(slice_raw, size=256)
            slice_enh_c = center_crop_2d(slice_enh, size=256)
            
            # Normalize them so SSIM and PSNR don't break
            slice_raw_n = normalize_to_01(slice_raw_c)
            slice_enh_n = normalize_to_01(slice_enh_c)
            
            # Calculate No-Reference quality assessment (Sharpness)
            sharp_raw = compute_sharpness(slice_raw_n)
            sharp_enh = compute_sharpness(slice_enh_n)
            
            # Calculate Reference-based SSIM & PSNR (assuming SR target is pseudo-high-res reference)
            # (Warning: For pure DIP without ground-truth 1.5T data, these compare SR-distortion versus Original 0.3T topology)
            val_ssim = ssim(slice_raw_n, slice_enh_n, data_range=1.0)
            val_psnr = psnr(slice_raw_n, slice_enh_n, data_range=1.0)
            
            # CNR estimation using simple thresholding for foreground (Otsu-like proxy)
            fg_mask_raw = slice_raw_n > 0.1
            bg_mask_raw = slice_raw_n <= 0.1
            cnr_raw = compute_cnr(slice_raw_n, fg_mask_raw, bg_mask_raw)
            
            fg_mask_enh = slice_enh_n > 0.1
            bg_mask_enh = slice_enh_n <= 0.1
            cnr_enh = compute_cnr(slice_enh_n, fg_mask_enh, bg_mask_enh)
            
            # Append Row
            results.append({
                'Subject': subj_id,
                'Modality': modality,
                'Diagnosis': diagnosis,
                'PSNR': round(val_psnr, 2),
                'SSIM': round(val_ssim, 3),
                'Raw_CNR': round(cnr_raw, 2),
                'Enh_CNR': round(cnr_enh, 2),
                'Raw_Sharpness': round(sharp_raw, 4),
                'Enh_Sharpness': round(sharp_enh, 4)
            })
            
            # Visualization saving
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            axes[0].imshow(np.rot90(slice_raw_n), cmap='gray')
            axes[0].set_title(f"Original 0.3T RAW\nCNR: {cnr_raw:.1f} | Sharpness (var): {sharp_raw:.4f}")
            axes[0].axis('off')
            
            axes[1].imshow(np.rot90(slice_enh_n), cmap='gray')
            axes[1].set_title(f"Enhanced 3D-SR\nCNR: {cnr_enh:.1f} | Sharpness (var): {sharp_enh:.4f}\nSSIM vs Raw: {val_ssim:.2f}")
            axes[1].axis('off')
            
            plt.suptitle(f"{subj_id} ({diagnosis}) - {modality}", fontsize=14)
            plt.tight_layout()
            plt.savefig(output_dir / f"{subj_id}_{modality}_dip_comparison.png", dpi=150)
            plt.close()
            
        except Exception as e:
            print(f"  [!] Failed to process {subj_id}: {e}")

    # Output Results Table
    df_results = pd.DataFrame(results)
    
    print("\n===============================")
    print("      DIP METRICS RESULTS      ")
    print("===============================\n")
    print(df_results.to_string(index=False))
    
    csv_out = output_dir / "01_dip_metrics_summary.csv"
    df_results.to_csv(csv_out, index=False)
    print(f"\n[+] Script finished. Check the '{output_dir.name}' folder for the side-by-side images and CSV report.")