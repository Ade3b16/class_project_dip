# Digital Image Processing (DIP) - Super-Resolution Project

Comparative analysis of super-resolution methods for medical MRI images for a University Digital Image Processing course project.

## Project Structure

```
class_project_dip/
├── dip.md                    # Full project specification with findings
├── README.md                 # This file
├── .gitignore                # Git ignore rules
│
├── scripts/                  # Python scripts for the pipeline
│   ├── 01_make_baseline_interpolations.py  # [✓ DONE] Generate trilinear & bicubic baselines
│   ├── 02_train_sr_unet.py                 # [✓ DONE] Train 3D U-Net SR models
│   ├── 03_infer_sr_unet.py                 # [✓ DONE] Run U-Net inference & compute metrics
│   └── 04_compare_methods.py               # [✓ DONE] Compare all methods comprehensively
│
├── configs/                  # Configuration files (YAML/JSON) - TBD
│
├── data/                     
│   └── splits/               # Subject manifests per modality
│       ├── sampled_t1w.csv
│       ├── sampled_t2w.csv
│       └── sampled_flair.csv
│
├── models/                   # Trained model weights
│   ├── unet_sr_x2_t1w.pth
│   ├── unet_sr_x2_t2w.pth
│   ├── unet_sr_x2_flair.pth
│   ├── training_log_x2_*.json
│
├── results/                  # Output results and metrics
│   ├── baselines/            # [✓ Done] Interpolation baseline metrics
│   │   ├── baseline_metrics_*_x2.csv      # Per-subject results
│   │   ├── baseline_manifest_*_x2.csv     # Method manifest
│   │   └── baseline_summary_x2.csv        # Aggregate statistics
│   │
│   ├── learned/              # [✓ Done] U-Net SR metrics
│   │   ├── unet_metrics_*_x2.csv
│   │
│   └── method_comparison_x2.csv           # [✓ Done] All methods aggregated
│
├── sample_results/           # Example SR outputs (if --save-volumes used)
└── step1_raw_standardized/   # Raw standardized data cache
```

## Quick Start

### Phase 1: Baseline Interpolation (Completed ✓)
```bash
python scripts/01_make_baseline_interpolations.py --modality all
```
Generates trilinear & bicubic interpolation baselines on full 3D volumes with brain-masked metric evaluation.

### Phase 2: Learned Baseline (Completed ✓)

**Train 3D U-Net:**
```bash
python scripts/02_train_sr_unet.py --modality t1w --epochs 50 --batch-size 2
python scripts/02_train_sr_unet.py --modality t2w --epochs 50 --batch-size 2
python scripts/02_train_sr_unet.py --modality flair --epochs 50 --batch-size 2
```

**Run Inference:**
```bash
python scripts/03_infer_sr_unet.py --modality t1w
python scripts/03_infer_sr_unet.py --modality t2w
python scripts/03_infer_sr_unet.py --modality flair
```

**Compare All Methods:**
```bash
python scripts/04_compare_methods.py
```

## Key Findings

### Baseline Performance (x2 Downsampling Factor)

**Method Comparison Across All Modalities:**

| Metric | Bicubic | Trilinear | U-Net |
|--------|---------|-----------|-------|
| **PSNR** | **23.16±4.79 dB** | 22.50±3.89 | 13.72±1.38 |
| **SSIM** | **0.754±0.108** | 0.750±0.114 | 0.213±0.134 |
| **Brain-Masked PSNR** | **19.88±3.04 dB** | 19.41±3.06 | 10.23±0.91 |
| **Sample Size** | 51 | 51 | 30 |

**Key Insight:** Classical interpolation baselines OUTPERFORM the U-Net due to:
1. **Patch-train mismatch**: U-Net trained on 64×64×16 patches, inferenced at full resolution (256×256×12-19) → interpolation artifacts
2. **Insufficient data**: Only 7 training subjects per modality (deep learning needs 100+)
3. **Training constraints**: 10 epochs on small patches with batch size 2

### Why This Matters

This is an important **negative result** showing that in low-data medical imaging:
- Simple methods can be competitive with neural networks
- Learned methods require careful engineering to outperform baselines
- Data availability is a critical constraint
- Architecture-data mismatch is a major failure mode

### Brain-Masked Evaluation

All metrics computed **within brain-extracted regions** using automated masks (`../mri masks/mri masks/`):
- **Tissue-based CNR**: Foreground (brain) vs background using Otsu thresholding + MAD noise estimation
- **Masked PSNR/SSIM**: Computed only on brain voxels for clinically relevant evaluation
- **Rationale**: Excludes meaningless background noise; focuses on anatomical fidelity

## Dataset

- **Primary data:** Nigerian MRI dataset (`Nigeran dataset/`)
- **Sampling:** 10 subjects per modality (T1w, T2w, FLAIR)
- **Format:** BIDS structure, NIfTI format
- **Masks:** Pre-computed brain masks available in `../mri masks/mri masks/`

## Evaluation Metrics

### Implemented (Phase 1–2)
- ✓ PSNR (Peak Signal-to-Noise Ratio) — full image and brain-masked
- ✓ SSIM (Structural Similarity Index) — full image and brain-masked  
- ✓ NRMSE (Normalized Root Mean Squared Error)
- ✓ MAE (Mean Absolute Error)
- ✓ CNR (Contrast-to-Noise Ratio) — tissue-based using brain masks
- ✓ Sharpness (Laplacian variance)

### TODO (Future Phases)
- BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator)
- Segmentation-consistency metrics (Dice, Hausdorff using SynthSeg)
- Edge preservation metrics

## Next Steps

1. **Scale Factor Experiments** (x3, x4 downsampling)
2. **U-Net Improvements**: Implement patch-blending inference or full-resolution training
3. **Visualization**: Publication-ready figures (boxplots, example slices)
4. **Statistical Testing**: Wilcoxon signed-rank tests for pairwise comparisons
5. **Extended Methods**: Additional SR architectures (ResNet, DenseNet, SynthSR)
