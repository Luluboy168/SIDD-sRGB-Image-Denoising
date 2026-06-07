# SIDD sRGB Image Denoising — Final Project Code
- **Group 10**
- **Members:** 黃柏翔111550028 / 陳晉祿111550056 / 藍逸薰111550017 / 陳冠達111550148

## Introduction

Smartphone cameras produce visible noise, especially in low light. This project addresses
**image denoising**: given a noisy sRGB image, recover its clean version. We target the
**SIDD Benchmark (sRGB, PSNR)** Kaggle competition, whose test set is 1280 noisy 256x256
blocks (40 scenes x 32 blocks each) with the ground truth withheld on the server.
A submission is the denoised blocks, scored by **PSNR** — higher is better.

## Scripts and Report Phases

| Script | Report phase | Method | Kaggle PSNR |
|---|---|---|---|
| `infer_baseline.py` | Phase 1 | NAFNet-width64 single forward (+ TLC, EMA fallback, float64 accum) | 40.3677 |
| `infer_tta.py` | Phase 2 | x8 self-ensemble TTA (4 rot x 2 flip) | 39.5528 |
| `infer_ensemble.py` | Phase 3 | 3-model ensemble (NAFNet + Restormer + CGNet), weighted average | **40.5795 (best)** |
| `finetune_nafnet.py` | Phase 4 | Fine-tune NAFNet on SIDD-Medium (training script) | n/a (training) |
| `infer_ensemble_finetuned.py` | Phase 4 | Ensemble using the fine-tuned NAFNet | 40.5583 |
| `infer_ensemble_v2.py` | Phase 5 | Mirror padding + TLC base_size sweep + EnsIR LSQ weighting | 40.3478 |
| `measure_tta_per_aug.py` | Table 4.2 | Per-augmentation PSNR measurement (analyzes Phase 2 regression) | n/a (analysis) |
| `make_qualitative_figs.py` | Figures 4.1 & 4.2 | Qualitative comparison + zoom-detail figure generator | n/a (figures) |
| `verify_csv.py` | utility | Submission CSV format checker | n/a (utility) |



## Environment Setup

- **Python**: 3.10 virtual environment.
- **PyTorch**: `2.6.0+cu124` (NVIDIA RTX 4090, Ada SM_89).
- **BasicSR**: install `basicsr`. The Restormer and CascadedGaze architectures are loaded
  through `basicsr.models.archs`; the inference scripts symlink `restormer_arch.py` and
  `CGNet_arch.py` into the venv's `basicsr/models/archs/` directory automatically
  (`_ensure_arch_installed`).
  - **`functional_tensor` patch**: recent torchvision removed
    `torchvision.transforms.functional_tensor`, which BasicSR still imports. Patch
    `basicsr/data/degradations.py` to import from
    `torchvision.transforms.functional` instead (or create a shim module). Without this
    patch BasicSR fails to import.
- **Model repositories** to clone next to the scripts (paths are referenced by the
  scripts as `code/NAFNet`, `code/Restormer`, `code/CascadedGaze`):
  - NAFNet: https://github.com/megvii-research/NAFNet
  - Restormer: https://github.com/swz30/Restormer
  - CascadedGaze (CGNet): https://github.com/Ascend-Research/CascadedGaze
- Other Python packages: `numpy`, `scipy`, `pandas`, `tqdm`, `Pillow`, `matplotlib`
  (the last only for `make_qualitative_figs.py`).
- **Project paths**: by default each script resolves the project root to its own directory
  (the folder containing the script). Set the `VRDL_ROOT` environment variable to override
  this with the project root, i.e. the directory that contains `data/`, `weights/`,
  `code/{NAFNet,Restormer,CascadedGaze}/`, and `submissions/`.

## Pretrained Weights

| File | Size | Model | Source |
|---|---|---|---|
| `NAFNet-SIDD-width64.pth` | 464 MB | NAFNet width-64 | NAFNet repo (megvii-research/NAFNet) release / Google Drive |
| `Restormer_SIDD.pth` | 104 MB | Restormer real denoising | Restormer repo (swz30/Restormer) pretrained models |
| `CGNet_SIDD.pth` | 477 MB | CascadedGaze | CascadedGaze repo (Ascend-Research/CascadedGaze) release |

Place the weights where each script's `--weights` / model-path arguments expect them
(see the script defaults).

## Data

| File | Purpose |
|---|---|
| `BenchmarkNoisyBlocksSrgb.mat` | Test input: 40 images x 32 blocks of 256x256, used to produce the Kaggle submission |
| `ValidationNoisyBlocksSrgb.mat` | Validation noisy blocks (local PSNR sanity / weight search) |
| `ValidationGtBlocksSrgb.mat` | Validation ground-truth blocks |
| SIDD-Medium sRGB (160 scenes, 320 pairs) | Fine-tuning data for `finetune_nafnet.py` (Phase 4) |

The SIDD data is available from the SIDD homepage (https://abdokamel.github.io/sidd/).
Validate fine-tuning **on the `.mat` validation set only** — PNG validation reads
systematically higher and misleads checkpoint selection.

## Usage

All inference paths accumulate in float64 and only quantize (clamp, x255, round, uint8)
at the very end.

### Phase 1 — baseline (plain run)
```bash
python infer_baseline.py
```
Runs NAFNet single-forward over the benchmark blocks and writes a submission CSV.

### Phase 3 — best ensemble (mode-driven)
The ensemble scripts (`infer_ensemble.py`, `infer_ensemble_finetuned.py`) take
`--mode`:
```bash
python infer_ensemble.py --mode sanity         # validation PSNR + ensemble-delta check
python infer_ensemble.py --mode weight-search   # grid-search per-model weights on validation
python infer_ensemble.py --mode test            # full benchmark inference, no submit side effects
python infer_ensemble.py --mode submit          # build the submission CSV (auto-aborts on negative delta)
```

### Phase 2 — TTA (analysis)
```bash
python infer_tta.py            # x8 self-ensemble; contains a safety abort because TTA regressed
python measure_tta_per_aug.py  # produces the per-augmentation PSNR table (report Table 4.2)
```

### Phase 4 — fine-tune NAFNet
```bash
python finetune_nafnet.py --smoke-test                       # quick sanity pass
python finetune_nafnet.py --iters 30000 --batch-size 16 --compile   # full fine-tune
```
Recipe defaults: AdamW lr 1e-5, cosine annealing, BF16, EMA 0.999, PSNR loss, validation
on the `.mat` set every 1000 iters. Use `infer_ensemble_finetuned.py` to re-ensemble with
the fine-tuned checkpoint.

### Phase 5 — mirror-pad + TLC sweep + EnsIR
```bash
python infer_ensemble_v2.py --mode sanity
python infer_ensemble_v2.py --mode tlc-sweep     # sweep TLC base_size factors
python infer_ensemble_v2.py --mode test
```

### Figures and CSV check
```bash
python make_qualitative_figs.py   # writes the qualitative comparison + zoom figures
python verify_csv.py [path/to/SubmitSrgb.csv]   # validates a submission CSV's byte format
```

## Submission CSV Format

- Two columns: `ID,BLOCK`.
- `ID` is `0..1279` (int64), contiguous.
- `BLOCK` is the base64 encoding of a `(256, 256, 3)` C-contiguous `uint8` array's
  `.tobytes()` (each base64 string is 262144 characters).
- The file has a header row plus 1280 data rows (1281 lines total).
- `verify_csv.py` checks all of the above, including an exact base64 round-trip.

## Performance Snapshot

The pipeline reaches a best Kaggle PSNR of **40.5795 dB** with a three-model
ensemble (NAFNet + Restormer + CascadedGaze), placing in the top-3 (equivalent rank-2) of
the historical leaderboard.
![alt text](image.png)
![alt text](image-1.png)