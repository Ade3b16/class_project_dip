import os
import pandas as pd
import numpy as np
import nibabel as nib
from pathlib import Path
import shutil

def preprocess_and_save_nifti(input_path, output_path):
    """
    Standardize the raw 0.3T clinical MRI:
    1. Reorient to standard RAS (Right, Anterior, Superior) anatomical orientation.
    2. Convert data to Float32.
    3. (Optional) Basic intensity clipping to remove massive outlier spikes if any.
    """
    img = nib.load(input_path)
    
    # 1. Reorient to canonical RAS to ensure all slices align the same way
    img_canonical = nib.as_closest_canonical(img)
    
    # 2. Get data and standardize types
    data = img_canonical.get_fdata().astype(np.float32)
    
    # Exclude extreme top 0.1% noise spikes (common in 0.3T raw data)
    vmin, vmax = np.percentile(data, (0, 99.9))
    data = np.clip(data, vmin, vmax)
    
    # Normalize to 0-1
    if vmax - vmin > 0:
        data = (data - vmin) / (vmax - vmin)

    # Save as new standard NIfTI
    new_img = nib.Nifti1Image(data, img_canonical.affine, img_canonical.header)
    nib.save(new_img, output_path)
    print(f"  [+] Saved Standardized NIfTI to: {output_path.name}")


if __name__ == "__main__":
    # Base paths
    SCRIPT_DIR = Path(__file__).parent.absolute()
    PROJECT_ROOT = SCRIPT_DIR.parent
    
    inventory_csv = PROJECT_ROOT / "Nigeran dataset" / "dataset_inventory.csv"
    
    # Target output folders
    out_dir = SCRIPT_DIR / "step1_raw_standardized"
    ax_dir = out_dir / "Axial"
    cor_dir = out_dir / "Coronal"
    sag_dir = out_dir / "Sagittal"
    
    for d in [ax_dir, cor_dir, sag_dir]:
        d.mkdir(parents=True, exist_ok=True)
        
    print(f"Loading master Nigerian dataset inventory: {inventory_csv.name}")
    df = pd.read_csv(inventory_csv)
    
    # 1. Filter out the different acquisition planes
    # Tag mapping based on the 'meta_tags' column in dataset_inventory.csv
    axial_scans = df[df['meta_tags'].str.contains('acq-axial', na=False, case=False)]
    coronal_scans = df[df['meta_tags'].str.contains('acq-coronal', na=False, case=False)]
    sagittal_scans = df[df['meta_tags'].str.contains('acq-sagittal', na=False, case=False)]
    
    # Grab 3 random distinct subjects for each plane
    axial_samples = axial_scans.drop_duplicates(subset=['subject_id']).head(3)
    coronal_samples = coronal_scans.drop_duplicates(subset=['subject_id']).head(3)
    sagittal_samples = sagittal_scans.drop_duplicates(subset=['subject_id']).head(3)
    
    # Process
    print(f"\n--- Processing 3 Axial T1 Scans ---")
    for idx, row in axial_samples.iterrows():
        subj_id = row['subject_id']
        in_path = row['nifti_path']
        out_path = ax_dir / f"{subj_id}_T1_axial_raw.nii.gz"
        preprocess_and_save_nifti(in_path, out_path)

    print(f"\n--- Processing 3 Coronal T1 Scans ---")
    for idx, row in coronal_samples.iterrows():
        subj_id = row['subject_id']
        in_path = row['nifti_path']
        out_path = cor_dir / f"{subj_id}_T1_coronal_raw.nii.gz"
        preprocess_and_save_nifti(in_path, out_path)

    print(f"\n--- Processing 3 Sagittal T1 Scans ---")
    for idx, row in sagittal_samples.iterrows():
        subj_id = row['subject_id']
        in_path = row['nifti_path']
        out_path = sag_dir / f"{subj_id}_T1_sagittal_raw.nii.gz"
        preprocess_and_save_nifti(in_path, out_path)

    print(f"\nDone! Fresh, preprocessed 0.3T datasets deposited in: {out_dir}")