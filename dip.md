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
