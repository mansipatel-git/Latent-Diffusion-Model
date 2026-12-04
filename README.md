# Latent Diffusion Model for Underwater Image Enhancement

B.Tech Project (BTP). We start from a conditional diffusion model with a lightweight transformer UNet (DM_underwater) and improve it in three ways:

1. **DPM-Solver++ and EMA.** A better sampler and averaged weights give higher quality with 2× faster inference and no extra training.
2. **VAE latent diffusion (LDM).** Diffusion runs on a 16×16×16 latent from a frozen pretrained VAE (`AuraDiffusion/16ch-vae`).
3. **Haar wavelet diffusion.** The VAE is replaced by a lossless Haar wavelet transform (64×64×12 input). This trains in about 9.5 h and loses no information.

## Results (UIEB, clean split: 800 train / 90 test, 128×128)

| Model | Sampler | PSNR (dB) | SSIM | Time / image | Training |
|---|---|---|---|---|---|
| Baseline (normal weights) | DDIM, paper steps, 10 | 24.62 | 0.9269 | 78 ms | ~22 h |
| Baseline + EMA | DDIM, paper steps, 10 | 24.80 | 0.9260 | 78 ms | ~22 h |
| **Baseline + EMA + DPM-Solver++** | DPM-Solver++, 5 | **24.90** | **0.9273** | **40 ms** | ~22 h |
| VAE-LDM + EMA | DPM-Solver++, 5 | 19.80 | 0.7419 | 48 ms | ~9.5 h |
| Wavelet + EMA | DPM-Solver++, 5 | 23.77 | 0.9252 | 41 ms | ~9.5 h |

No-reference scores on UIEB **Challenging-60** (higher is better):

| | Input | Baseline | +EMA+DPM++ | VAE-LDM | Wavelet |
|---|---|---|---|---|---|
| UIQM | 2.292 | 3.010 | 3.028 | 3.026 | **3.052** |
| UCIQE | 0.3286 | 0.3648 | 0.3638 | **0.3799** | 0.3573 |

The VAE ceiling is 25.6 dB (encode → decode only, with no diffusion), which explains why LDM is lower. Full tables are in `experiments_sampler/*/summary.md`. Plots are in `analysis/plots/`.

## Demo Results

The **Compare all** page of the Gradio demo (`demo/app.py`). You upload a raw underwater photo and, optionally, its clean reference:

![Demo: upload raw photo and reference](docs/demo/compare_upload.png)

All four models enhance the photo. With a reference, the page shows PSNR and SSIM. It always shows UIQM (change vs raw in brackets) and UCIQE:

![Demo: outputs of all four models with metrics](docs/demo/compare_results.png)

On this turtle photo, the **Wavelet** model gives the best PSNR (23.31 dB), SSIM (0.9221) and UIQM (3.081, +0.54 vs raw).

## Repository layout

```
config/         train / test configs  (pixel_*, ldm_*, wavelet_*; *_noema = without EMA weights)
model/          diffusion + transformer UNet (ddpm_trans_modules), dpm_solver/, latent/ (VAE), wavelet/ (Haar)
core/, data/    logger, metrics (PSNR/SSIM), dataset loader
demo/           Gradio web app: all 4 models + compare page (PSNR, SSIM, UIQM, UCIQE)
scripts/        compare_samplers.py, prepare_uieb_resized.py, vae_ceiling.py
analysis/       eval_noref.py (UIQM/UCIQE), make_plots.py, test_time_ensemble.py, check_wavelet.py
experiments_train/*/logs   training logs of the 3 final models
experiments_sampler/       result tables (summary.md / summary.csv / per_image.csv)
DPM_SOLVER.md, EMA.md, LDM.md, WAVELET.md   notes on each modification
train.py, infer.py         original training / inference entry points
```

## 1. Install

```bash
git clone https://github.com/mansipatel-git/Latent-Diffusion-Model.git
cd Latent-Diffusion-Model
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Use Python 3.10. A CUDA GPU is recommended; the demo also runs on CPU, but slower.

## 2. Download the trained weights

Download **`checkpoints.zip`** (258 MB) from the repo's **Releases** page and unzip it **in the repo root**:

```bash
unzip checkpoints.zip        # creates experiments_train/<run>/checkpoint/I500000_E10000_{gen,ema}.pth
```

SHA-256: `78aaddfd0a34d0c652357c5201b0f9a5048170bec08f25bed5856ec63dbb3639`

| File | Used by |
|---|---|
| `pixel_underwater_128_261112_070147/.../I500000_E10000_gen.pth` | Baseline (normal weights) |
| `pixel_underwater_128_261112_070147/.../I500000_E10000_ema.pth` | Baseline + EMA (+ DPM-Solver++) |
| `ldm_underwater_128_261113_055052/.../I500000_E10000_{gen,ema}.pth` | VAE-LDM |
| `wavelet_underwater_128_261125_101322/.../I500000_E10000_{gen,ema}.pth` | Wavelet |

Both files of each model are needed: the loader reads `_gen.pth` first and then replaces it with `_ema.pth`.

The **VAE** for the LDM model (`AuraDiffusion/16ch-vae`) is downloaded automatically from Hugging Face the first time the model runs.

## 3. Run the demo

```bash
python demo/app.py --gpu 0                    # open http://localhost:7860
python demo/app.py --gpu 0 --share            # also prints a temporary public gradio.live link
python demo/app.py --gpu "" --host 0.0.0.0    # CPU, reachable from outside (cloud VM / Docker)
```

Pages: `/` (home), `/baseline`, `/best`, `/ldm`, `/wavelet`, and `/compare`. On `/compare` you upload a raw photo and, optionally, its reference. The page shows all four outputs side by side with PSNR, SSIM, UIQM and UCIQE.

Add `--offline` when the VAE is already cached and the machine has no internet.

## 4. Dataset (only needed for testing or training)

We use [UIEB](https://li-chongyi.github.io/proj_benchmark.html): 890 paired images plus Challenging-60. Our clean split has 800 train and 90 test images, with no image in both. The dataset is **not** included in this repo; download it from the official page.

Expected layout:

```
dataset/UIEB/{sr_16_128,hr_128}/{train,test}/     # sr = raw underwater input, hr = reference
python scripts/prepare_uieb_resized.py --res 128  # -> dataset/UIEB_128/{train,test}/{sr_16_128,hr_128}/
```

## 5. Test

```bash
# PSNR / SSIM / time for each sampler and step count (needs a GPU)
python scripts/compare_samplers.py -c config/pixel_test_128.json   --samplers ddim_paper dpm++ --steps 10 5
python scripts/compare_samplers.py -c config/ldm_test_128.json     --samplers dpm++ --steps 5
python scripts/compare_samplers.py -c config/wavelet_test_128.json --samplers dpm++ --steps 5

# UIQM / UCIQE for all 4 models (no reference needed, e.g. Challenging-60)
python analysis/eval_noref.py --gpu 0 --input_dir dataset/UIEB_C60 --ref_dir ""
```

## 6. Train

```bash
python train.py -p train -c config/pixel_train_128.json    # baseline (pixel space), ~22 h on 1 GPU
python train.py -p train -c config/ldm_train_128.json      # VAE latent diffusion, ~9.5 h
python train.py -p train -c config/wavelet_train_128.json  # Haar wavelet diffusion, ~9.5 h
```

Settings: batch 16, 500,000 iterations (10,000 epochs), Adam lr 1e-4, L1 loss on noise, linear β 1e-6 → 1e-2, 2000 diffusion steps, EMA decay 0.9999 starting at step 5000. Model size is 10.71 M parameters.

## 7. Deploy (notes for later)

- **Hugging Face Space (Gradio):** upload this repo plus the unzipped weights. Set the app file to `demo/app.py` and start it with `--host 0.0.0.0 --port 7860 --gpu ""` on CPU hardware, or `--gpu 0` on GPU hardware.
- **Cloud VM or lab server:** `python demo/app.py --gpu 0 --host 0.0.0.0`, or keep `127.0.0.1` and use an SSH tunnel: `ssh -L 7860:127.0.0.1:7860 user@server`.
- The models run at 128×128. Larger photos are resized for the model.

## Credits

Baseline code and architecture come from *"Underwater Image Enhancement by Transformer-based Diffusion Model with Non-uniform Sampling for Skip Strategy"* (DM_underwater). DPM-Solver++ follows Lu et al. (2022). The VAE is `AuraDiffusion/16ch-vae`. The dataset is UIEB (Li et al., 2019).
