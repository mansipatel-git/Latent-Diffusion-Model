# Wavelet diffusion (lossless "latent" diffusion)

The diffusion model runs on **Haar wavelet bands** instead of VAE latents.
The wavelet is a fixed formula: it has no weights, needs no training, and is
**exactly reversible**, so there is no quality limit like the VAE's 25.6 dB.

```
image 128×128×3 ──Haar DWT──► 4 bands 64×64×12 (LL colour, LH/HL edges, HH detail)
      ─► diffusion (same UNet, EMA, DPM-Solver++) on the bands ─► inverse DWT ─► image
```

## Files
| File | What |
|---|---|
| `model/wavelet/haar.py` | `HaarTransform`: `encode` (image → 12 bands) and `decode` (bands → image), same interface as the VAE |
| `model/networks.py` | `"latent": {"enabled": true, "type": "wavelet"}` selects it. Other configs behave exactly as before |
| `config/wavelet_train_128.json` | Training: UIEB_128/train, 500k steps, batch 16, EMA, UNet 24 → 12 channels at 64×64 |
| `config/wavelet_test_128.json` | Testing on the 90 UIEB_128/test images (set `resume_state` after training) |

## Checks done (CPU, 2026-11-25), 9/9 passed
- **Reversible:** decode(encode(x)) == x on real UIEB images, with max error 1.2e-7 (0.00002 grey levels).
- **Existing configs unchanged:** the pixel and VAE-LDM models build exactly as before, with the same parameter counts.
- **The wavelet model works:** 10.71M UNet parameters, training loss and backpropagation work, and DPM-Solver++ sampling gives a 128×128 image.
- **Speed:** one training step was about 4.4× faster than the pixel model on CPU. The GPU speed-up is probably smaller.

## Train (start only when a GPU is free)
```bash
cd ~/Mansi/BTP/DM_underwater
nvidia-smi
tmux new -s wavelet
~/Mansi/BTP/venv_underwater/bin/python train.py -c config/wavelet_train_128.json -gpu 0
```
The output goes to `experiments_train/wavelet_underwater_128_<date_time>/`.

## Test after training
1. Set `resume_state` in `config/wavelet_test_128.json` to `experiments_train/wavelet_underwater_128_<date_time>/checkpoint/I500000_E10000`.
2. Run `python train.py -p val -c config/wavelet_test_128.json -gpu 0` (PSNR/SSIM).
3. Run `python scripts/compare_samplers.py -c config/wavelet_test_128.json --gpu 0` (all samplers).
