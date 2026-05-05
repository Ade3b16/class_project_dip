"""
Sample MRI dataset by scanning directory structure.
Extract T1, T2, and FLAIR for 10 unique subjects each.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Set random seed for reproducibility
np.random.seed(42)

dataset_dir = Path(r"c:\Users\KAPLAN\Documents\Zainab's thesis\mri research\Nigeran dataset")

# Find all subject directories
subject_dirs = sorted([d for d in dataset_dir.glob("sub-*") if d.is_dir()])
unique_subjects = sorted(set(d.name.split('.')[0] for d in subject_dirs))

print(f"Total unique subjects: {len(unique_subjects)}")

# Map modalities to file patterns
modalities = {
    'T1w': 't1.nii.gz',
    'T2w': 't2.nii.gz',
    'FLAIR': 'flair.nii.gz'
}

sampled_data = {}

for modality, filename in modalities.items():
    print(f"\nScanning {modality} ({filename})...")
    
    found_subjects = []
    for subject_base in unique_subjects:
        # Check all session/run variants of this subject
        matching_dirs = list(dataset_dir.glob(f"{subject_base}*"))
        for subj_dir in matching_dirs:
            nifti_files = list(subj_dir.rglob(filename))
            if nifti_files:
                found_subjects.append({
                    'subject_id': subject_base,
                    'full_subject_id': subj_dir.name,
                    'nifti_path': str(nifti_files[0]),  # First occurrence
                    'modality': modality
                })
                break  # Only take first for this subject
    
    print(f"  Found {modality} in {len(found_subjects)} subject variants")
    
    # Sample 10 unique subjects
    if len(found_subjects) >= 10:
        sampled_indices = np.random.choice(len(found_subjects), size=10, replace=False)
        sampled_list = [found_subjects[i] for i in sorted(sampled_indices)]
        sampled_data[modality] = pd.DataFrame(sampled_list)
        print(f"  ✓ Sampled 10 subjects:")
        for row in sampled_list:
            print(f"    - {row['full_subject_id']}")
    else:
        print(f"  WARNING: Only {len(found_subjects)} found, using all available")
        sampled_data[modality] = pd.DataFrame(found_subjects)

# Create output directory
output_dir = Path(r"c:\Users\KAPLAN\Documents\Zainab's thesis\mri research\class_project_dip\data\splits")
output_dir.mkdir(parents=True, exist_ok=True)

# Save sampled data
for modality, sampled_df in sampled_data.items():
    output_file = output_dir / f"sampled_{modality.lower()}.csv"
    sampled_df.to_csv(output_file, index=False)
    print(f"\n✓ Saved: {output_file}")
    print(f"  Rows: {len(sampled_df)}")

print("\n" + "="*60)
print("Sampling complete!")
