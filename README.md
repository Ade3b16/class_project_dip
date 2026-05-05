# Digital Image Processing (DIP) - Super-Resolution Project

Comparative analysis of super-resolution methods for medical MRI images for a University of Pennsylvania Digital Image Processing course project.

## Project Structure

```
class_project_dip/
├── dip.md                    # Project specification and planning
├── README.md                 # This file
├── .gitignore                # Git ignore rules
│
├── scripts/                  # Python scripts for the pipeline
│   ├── 00_prepare_raw_baseline.py       # Preprocess MRI volumes
│   ├── 01_make_lr_pairs.py              # Generate LR-HR pairs
│   ├── 02_train_sr.py                   # Train SR models
│   ├── 03_infer_sr.py                   # Run inference
│   ├── 04_evaluate_metrics.py           # Compute evaluation metrics
│   └── 05_visualise_results.py          # Create figures and plots
│
├── configs/                  # Configuration files (YAML/JSON)
│   ├── preprocess.yaml
│   ├── training.yaml
│   └── inference.yaml
│
├── data/                     # Cached preprocessed MRI data
│   ├── preprocessed/         # Standard HR volumes
│   ├── lr_pairs/             # LR-HR training pairs
│   └── splits/               # Train/val/test manifests
│
├── results/                  # Output results and metrics
│   ├── sr_outputs/           # SR inference results by method
│   ├── metrics/              # Evaluation metrics (CSV)
│   └── figures/              # Generated visualization figures
│
├── sample_results/           # Example outputs (existing)
└── step1_raw_standardized/   # Raw standardized data cache (existing)
```

## Quick Start

1. **Prepare raw baseline:**
   ```bash
   python scripts/00_prepare_raw_baseline.py
   ```

2. **Generate LR-HR pairs:**
   ```bash
   python scripts/01_make_lr_pairs.py --config configs/preprocess.yaml
   ```

3. **Train SR models:**
   ```bash
   python scripts/02_train_sr.py --config configs/training.yaml
   ```

4. **Run inference:**
   ```bash
   python scripts/03_infer_sr.py --config configs/inference.yaml
   ```

5. **Evaluate metrics:**
   ```bash
   python scripts/04_evaluate_metrics.py
   ```

6. **Visualize results:**
   ```bash
   python scripts/05_visualise_results.py
   ```

## Dataset

- **Primary data:** Nigerian MRI dataset (`Nigeran dataset/`)
- **Format:** BIDS structure with nifti files
- **Target modalities:** T1-weighted (primary), FLAIR, others (extended)

## Evaluation Metrics

- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)
- BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator)
- CNR (Contrast-to-Noise Ratio)
- SNR (Signal-to-Noise Ratio)
- Segmentation-consistency metrics (Dice, Hausdorff)
- Edge preservation metrics

## References

See `dip.md` for detailed project specification and references.
