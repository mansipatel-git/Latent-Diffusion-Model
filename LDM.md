# Latent Diffusion (LDM) version of DM_underwater

The diffusion model can now run in the latent space of a frozen, pretrained VAE
instead of on RGB pixels. The pixel model is unchanged and still works with its
own configs.

```
Pixel model : [underwater RGB, noisy clean RGB]  6ch  HxW    -> UNet -> noise 3ch
Latent model: [E(underwater),  noisy E(clean)]  32ch  H/8xW/8 -> UNet -> noise 16ch -> VAE decoder -> RGB
```

The noise schedule, L1 noise loss, UNet architecture and 10-step DDIM sampler
(the paper's non-uniform skip steps) are shared. The two models differ only in
where diffusion happens.

## Files
| File | Purpose |
|---|---|
| `model/latent/vae.py` | `FrozenVAE`: loads a pretrained diffusers `AutoencoderKL` and does encode/decode with scale/shift normalisation. Kept out of the checkpoint and the optimizer. |
| `model/latent/latent_diffusion.py` | `LatentGaussianDiffusion`: encodes the batch, runs the usual diffusion loss and sampler on latents, and decodes the result. |
| `model/networks.py` | Picks the latent model when the config has `"latent": {"enabled": true}`. |
| `scripts/prepare_uieb_resized.py` | Makes `dataset/UIEB_<res>/{train,test}` from the de-duplicated `dataset/UIEB` split. |
| `scripts/vae_ceiling.py` | Measures the best PSNR/SSIM any LDM can reach with a given VAE (encode→decode of the references). |
| `config/ldm_{train,test}_{128,256}.json` | LDM configs. |
| `config/pixel_{train,test}_128.json` | Clean pixel baseline configs (same data and settings) for comparison. |

## Choice of VAE (VAE ceiling on the 90 UIEB test images)
| VAE | Latent | @128 PSNR / SSIM | @256 PSNR / SSIM |
|---|---|---|---|
| stabilityai/sd-vae-ft-mse | 4ch | 22.11 / 0.600 | 23.74 / 0.645 |
| stabilityai/sdxl-vae | 4ch | 22.14 / 0.619 | 23.84 / 0.663 |
| ostris/vae-kl-f8-d16 | 16ch | 25.37 / 0.798 | 27.02 / 0.818 |
| **AuraDiffusion/16ch-vae** (used) | 16ch | **25.63 / 0.824** | **28.27 / 0.855** |
| do nothing (input vs reference) | – | 16.81 / 0.758 | 16.71 / 0.760 |

4-channel VAEs lose too much underwater texture at these sizes, so the configs
use the 16-channel AuraDiffusion VAE. Its built-in scaling factor (0.18215) does
not match its latents, so `scale_factor` = 1.172 was measured on the training set
(latent std 0.155 → 1.0).

## Usage (from the repo root)
```bash
P=~/Mansi/BTP/venv_underwater/bin/python
$P scripts/prepare_uieb_resized.py --res 128      # and/or --res 256 (already done)
CUDA_VISIBLE_DEVICES=0 $P scripts/vae_ceiling.py --res 128 256 --pretrained AuraDiffusion/16ch-vae

# train (GPU set by "gpu_ids" in the config)
nohup $P train.py -c config/ldm_train_128.json > ldm128.out 2>&1 &
# test: first set "resume_state" in the test config to the trained checkpoint, e.g.
#   experiments_train/ldm_underwater_128_<timestamp>/checkpoint/I500000_E10000
$P train.py -p val -c config/ldm_test_128.json
```

## Measured on one L40S (batch 16, smoke test)
| Model | s / iteration | 500k iterations | Peak GPU memory |
|---|---|---|---|
| pixel 128 | 0.16 | ~22 h | 12.6 GB |
| LDM 128 | 0.068 | ~9.5 h | 2.1 GB |
| LDM 256 | 0.26 | ~36 h | 10.4 GB |

LDM 256 is slower mainly because the VAE encodes every batch at 256×256 on the
fly. Pre-computing the latents once would remove most of that cost.

## Fast sampling
The LDM works with all samplers in `model/dpm_solver/`: DDPM, DDIM and
DPM-Solver++. They run on the latents and decode at the end. See `DPM_SOLVER.md`.

## Notes
- Validation during training runs on 5 training images (for monitoring only).
  Report the final checkpoint on the test set; don't pick the checkpoint by test score.
- PSNR/SSIM for LDM-128 vs pixel-128 are directly comparable. LDM-256 is evaluated
  at 256×256, so compare it with care or downsample its outputs to 128.
