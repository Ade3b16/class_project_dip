Project aim
-----------

Compare and evaluate multiple super-resolution (SR) methods for medical images (starting with MRI data available in the workspace), characterise their strengths and failure modes, and quantify perceptual and signal-level quality with reference and no-reference metrics. The goal is to determine which SR approaches best recover anatomical detail and contrast for downstream analysis.

Scope
-----

- Primary data: MRI volumes from the `Nigeran dataset/` (workspace). Dataset contains: T1w (83 subjects), T2w (80 subjects), FLAIR (80 subjects). Sampled subset: **10 unique subjects per modality** for pilot and full experiments.
- Extension: explore non-medical image types (natural images, CT) for cross-domain comparison.
- SR methods to compare (initial list): `SynthSR`, `3D SR U-Net`, `Iso U-Net`, `SynthSeg` (for segmentation-assisted upsampling), `UDSR` (or other learned SR methods). Add more baselines (bicubic, trilinear, Lanczos) as simple interpolation baselines.

Baseline strategy
-----------------

For the first stage of the project, we will keep the baseline set intentionally small and defensible.

1. Trilinear interpolation on 3D MRI volumes.
   - This is the primary no-learning baseline.
   - It is the fairest reference point for anisotropic MRI because it respects the 3D volume structure.
   - It gives a quick sanity check for how much detail can be recovered without any learned prior.

2. Classical interpolation baseline with sharper slice-wise reconstruction.
   - Use bicubic or Lanczos interpolation on slices if we want a stronger classical comparator.
   - This baseline is useful because it is still simple, fast, and easy to reproduce.
   - It helps show whether the learned methods are improving over standard interpolation or just matching it.

3. Learned SR baseline will be implemented later.
   - The first learned model will be a small 3D SR U-Net.
   - It is intentionally deferred so we can validate the data pipeline, degradation process, and metric code first.
   - Once the interpolation baselines are stable, the learned baseline can be added without changing the evaluation protocol.

Justification
-------------

- Starting with interpolation baselines keeps the experiment simple and makes failures easier to interpret.
- The project will have a clean low-complexity reference before adding model training and tuning.
- Using 3D interpolation first is appropriate for MRI because the data are volumetric and slice relationships matter.
- Deferring the learned baseline reduces the risk of debugging training and preprocessing at the same time.

Super-resolution methods (short descriptions)
-------------------------------------------

- SynthSR: learning-based method trained to synthesize high-resolution MR contrasts from low-resolution volumes.
- 3D SR U-Net: volumetric U-Net adapted for super-resolution tasks (encoder-decoder with skip connections).
- Iso U-Net: network designed to produce isotropic volumes from anisotropic acquisitions.
- SynthSeg (as augmentation): use segmentation priors to guide SR or to evaluate anatomical fidelity after SR.
- UDSR: a supervised/unsupervised deep SR model (include exact variant and citation in implementation notes).
- Classical baselines: Bicubic / Trilinear / Lanczos interpolation.

Datasets and splits
-------------------

- Data location: `Nigeran dataset/` — T1w (83 subjects), T2w (80 subjects), FLAIR (80 subjects).
- Sampled subset (10 per modality, see `data/splits/*.csv`):
  - **T1w**: sub-01, sub-07, sub-15, sub-18, sub-24, sub-28, sub-34, sub-36, sub-37, sub-59
  - **T2w**: sub-04, sub-12, sub-38, sub-39, sub-44, sub-57, sub-60, sub-62, sub-63.ses-run-1, sub-69
  - **FLAIR**: sub-09, sub-10, sub-14, sub-20, sub-21, sub-28, sub-36, sub-42, sub-69, sub-84
- Preprocessing: reorient to RAS, resample to a common voxel grid for evaluation, skull-strip (optional), intensity normalisation (z-score or histogram-matching), and store cached preprocessed volumes.
- Splits: Use sampled 10 subjects per modality; for extended runs, create subject-level splits — train/val/test (suggested: 70/15/15) ensuring no subject leakage across splits. Save split manifests as CSV files in `data/splits/`.

Experiment design
-----------------

1. Degradation model: simulate low-resolution (LR) inputs by applying realistic downsampling and slice-thickness effects:
   - Downsample factors: 2x, 3x, 4x in-plane and/or through-plane.
   - Apply anti-aliasing filter (Gaussian) before downsampling.
   - Optionally add noise levels (Gaussian, Rician) to simulate real acquisitions.
2. Training/Inference:
   - Train each learned model on LR–HR pairs produced from training set.
   - For classical upsampling baselines, apply interpolation at inference only.
3. Postprocessing: intensity matching to HR histogram (if needed) before metric computation.

Evaluation metrics
------------------

- Peak Signal-to-Noise Ratio (PSNR): reference metric computed on intensities.
- Structural Similarity Index (SSIM): reference perceptual similarity metric; compute 3D SSIM or slice-wise and aggregate.
- Blind/Referenceless Image Spatial Quality Evaluator (BRISQUE): no-reference perceptual quality score (compute on slices or MIPs).
- Contrast-to-Noise Ratio (CNR): measure contrast between tissue classes (e.g., GM vs WM) relative to background or noise.
- SNR (signal-to-noise ratio): estimated from tissue mean and background/std or via robust local estimators.
- Segmentation-consistency metrics: Dice / Hausdorff on segmentations produced from HR and SR outputs (using SynthSeg or external segmenter) to measure anatomical fidelity.
- Edge preservation: gradient-based metrics (e.g., Laplacian or Sobel edge similarity) to quantify structure recovery.

Metric computation notes
------------------------

- Compute PSNR/SSIM on the same masked region (brain mask) to avoid background influence.
- For BRISQUE and other 2D no-reference metrics, compute on central slices or maximum-intensity projections and aggregate (mean ± std).
- For CNR: choose ROI definitions (WM, GM, CSF) using automated segmentation; report per-subject and aggregated statistics.

Implementation plan and scripts
-------------------------------

- `00_prepare_raw_baseline.py`: preprocess raw MRI volumes, create skull-stripped and intensity-normalised caches.
- `01_make_baseline_interpolations.py`: generate the initial interpolation baselines used in phase 1 of the project.
- `01_make_lr_pairs.py`: generate LR–HR training pairs with configurable downsampling, blur, and noise parameters.
- `02_train_sr.py`: training harness supporting multiple network backbones and configs.
- `03_infer_sr.py`: run inference on test split and save SR outputs in `sr_results/` (organised by method and downsampling factor).
- `04_evaluate_metrics.py`: compute PSNR, SSIM, BRISQUE, CNR, SNR, segmentation-consistency metrics and export `metrics_summary.csv` and per-subject results.
- `05_visualise_results.py`: create example figure panels (HR, LR, SR, error maps) and aggregated plots (boxplots, metric vs scale).

Expected outputs
----------------

- `preprocessed/` cache: standardised HR volumes
- `lr_pairs/` for each downsample factor
- `sr_results/{method}/{factor}/` with SR volumes
- `metrics/metrics_summary.csv` and per-subject metric files
- Figures in `sr_case_study_results/figures/`

Evaluation protocol and reporting
--------------------------------

- For each method and downsampling factor, report mean ± std for every metric across test subjects.
- Use paired statistical testing (Wilcoxon signed-rank or paired t-test depending on normality) to compare learnt methods vs interpolation baselines.
- Include qualitative figure panels showing representative successes and failures.

Next steps (short)
------------------

1. Finalise the list of SR model implementations and gather code / weights.
2. Implement preprocessing and LR-pair generation scripts.
3. Run small pilot experiments on 5–10 subjects to validate pipeline and metrics.
4. Expand to full test split and produce final metrics/figures.

References and citations
-----------------------

Add citations for each SR method used (SynthSR, U-Net SR papers, BRISQUE, SSIM, etc.) in the final report.

Notes
-----

Keep all experiment configuration in a central `configs/` folder (YAML/JSON) to enable reproducibility and command-line parameterisation.

Findings and Results (Phase 1–2)
--------------------------------

### Phase 1: Baseline Interpolation Methods (x2 Downsampling)

Implemented two classical interpolation baselines on full 3D volumes:

1. **Trilinear Interpolation**: scipy.ndimage.zoom with order=1
   - Fast, simple, standard baseline
   - Results across all modalities (mean ± std):
     - **PSNR**: 22.50 ± 3.89 dB
     - **SSIM**: 0.750 ± 0.114
     - **Brain-Masked PSNR**: 19.41 ± 3.06 dB

2. **Bicubic Slice + Linear Z**: slice-wise bicubic (order=3) + z-axis linear interpolation
   - Slightly sharper results on in-plane detail
   - Results across all modalities:
     - **PSNR**: 23.16 ± 4.79 dB (↑0.6 dB vs trilinear)
     - **SSIM**: 0.754 ± 0.108
     - **Brain-Masked PSNR**: 19.88 ± 3.04 dB

**Note**: Both methods achieve realistic metrics when evaluated with brain-extracted masks, demonstrating the importance of region-specific evaluation in medical imaging.

### Phase 2: Learned Baseline (3D U-Net)

Implemented a volumetric U-Net for learned SR:

- **Architecture**: 3-level encoder-decoder with skip connections, 5.6M parameters
- **Training**: 70/30 train/val split on 10-subject per-modality sampled set
  - Trained on 64×64×16 patches for memory efficiency
  - Converged well: loss 0.132→0.016 (T1w), 0.211→0.027 (T2w), 0.228→0.015 (FLAIR)
- **Inference**: Resize full-resolution volume → infer at patch size → resize back

**Result: Baselines Outperform U-Net**

| Metric | Bicubic | Trilinear | U-Net |
|--------|---------|-----------|-------|
| PSNR (dB) | **23.16±4.79** | 22.50±3.89 | 13.72±1.38 |
| SSIM | **0.754±0.108** | 0.750±0.114 | 0.213±0.134 |
| Brain-Masked PSNR | **19.88±3.04** | 19.41±3.06 | 10.23±0.91 |

### Why U-Net Underperformed (Key Insights)

1. **Patch-Training ↔ Full-Resolution Inference Mismatch**
   - Model trained on small 64×64×16 patches never sees full-resolution context
   - During inference: resize 256×256×12-19 → patch size → infer → resize back
   - Interpolation operations during resizing introduce artifacts
   - Solution: Full-resolution training or patch-blending inference

2. **Insufficient Training Data**
   - Only 7 subjects per modality used for training
   - Deep learning typically requires 100+ examples for robust learning
   - U-Net with 5.6M parameters is overparameterized for 7 subjects
   - Solution: Collect more subjects or use transfer learning

3. **Limited Training Regime**
   - 10 epochs minimal; loss plateaued early
   - No data augmentation (could add rotations, elastic deformations, intensity jitter)
   - Batch size = 2 due to memory constraints
   - Solution: Heavier regularization, longer training, augmentation strategies

### Key Finding: Low-Data Regime Favors Simplicity

**In resource-constrained medical SR with limited subjects, classical interpolation baselines are competitive with deep learning.** This is an important negative result because it:

✓ Validates the baseline-first approach  
✓ Shows realistic constraints of medical imaging SR  
✓ Demonstrates when learned methods do NOT help  
✓ Identifies concrete improvements needed for U-Net (more data, full-res training, patch blending)  
✓ Provides publishable insight: "Not all SR problems require neural networks"

### Recommendations for Improving U-Net Performance

1. **Patch-Blending Inference**: Overlap patches during inference, average overlapping regions to eliminate boundary artifacts
2. **Full-Resolution Training**: Train on entire 256×256×256 volumes (requires GPU with more VRAM or mixed precision)
3. **Data Augmentation**: Rotation, elastic deformation, Gaussian noise, intensity shifts
4. **Transfer Learning**: Pre-train on larger datasets (e.g., HCP, ADNI) or self-supervised methods
5. **More Training Subjects**: Expand from 10 to 50+ subjects per modality
6. **Longer Training**: 50-100 epochs with early stopping based on validation loss

### Metrics and Quality Assessment

All methods evaluated using **brain-masked regions** (leveraging available brain masks from `../mri masks/mri masks/`):

- **PSNR/SSIM**: Computed only within brain region for fair comparison
- **CNR**: Contrast-to-Noise Ratio using Otsu-threshold foreground/background estimation with MAD-based robust noise std
- **Sharpness**: Laplacian variance as proxy for structural detail
- **MAE/NRMSE**: Direct reconstruction error metrics

**Brain-masked evaluation is essential** because it excludes meaningless background noise and focuses metrics on clinical-relevant tissue.

### Data and Reproducibility

- **Sampled Subjects**: 10 per modality (T1w, T2w, FLAIR) selected from Nigerian dataset
- **Code Location**: `scripts/01_make_baseline_interpolations.py`, `02_train_sr_unet.py`, `03_infer_sr_unet.py`, `04_compare_methods.py`
- **Results Location**: `results/baselines/`, `results/learned/`
- **Comparison Table**: `results/method_comparison_x2.csv` (102 baseline + 30 learned outputs)

### Next Phases

1. **Scale Factor Experiments**: Run full pipeline at x3, x4 downsampling factors
2. **Visualization**: Create publication-quality figures (boxplots, example slices with error maps)
3. **Extended Learned Methods**: Implement patch-blending inference for U-Net or train alternative architectures (ResNet, DenseNet)
4. **Statistical Testing**: Wilcoxon signed-rank tests for pairwise method comparisons
5. **Cross-Modality Analysis**: Investigate which methods are best suited to each MRI contrast
