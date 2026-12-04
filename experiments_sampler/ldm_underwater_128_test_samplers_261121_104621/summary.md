# Sampler comparison: ldm_underwater_128_test

- model: LDM 128px, checkpoint `experiments_train/ldm_underwater_128_261113_055052/checkpoint/I500000_E10000` (EMA weights)
- 90 test images from `dataset/UIEB_128/test`, same start noise (seed 44444) for every sampler
- DPM-Solver++ order 2, timesteps `time_uniform`; time = mean over 10 images, batch 1

| Sampler | Steps (NFE) | PSNR (dB) | SSIM | ms / image | Speed-up vs DDIM-paper |
|---|---|---|---|---|---|
| DDPM | 2000 | 19.78 ± 2.53 | 0.7409 | 15653.3 | 0.01x |
| DDIM-paper | 10 | 19.81 ± 2.53 | 0.7421 | 85.0 | 1.00x |
| DDIM | 50 | 19.81 ± 2.54 | 0.7419 | 393.6 | 0.22x |
| DDIM | 20 | 19.81 ± 2.54 | 0.7420 | 162.3 | 0.52x |
| DDIM | 10 | 19.81 ± 2.53 | 0.7421 | 85.8 | 0.99x |
| DDIM | 5 | 19.80 ± 2.53 | 0.7420 | 46.7 | 1.82x |
| DDIM | 4 | 19.80 ± 2.53 | 0.7419 | 39.3 | 2.17x |
| DPM-Solver++ | 50 | 19.81 ± 2.54 | 0.7419 | 404.7 | 0.21x |
| DPM-Solver++ | 20 | 19.81 ± 2.54 | 0.7420 | 167.4 | 0.51x |
| DPM-Solver++ | 10 | 19.81 ± 2.54 | 0.7421 | 87.7 | 0.97x |
| DPM-Solver++ | 5 | 19.80 ± 2.53 | 0.7419 | 48.1 | 1.77x |
| DPM-Solver++ | 4 | 19.80 ± 2.53 | 0.7418 | 40.3 | 2.11x |
