# Sampler comparison: ldm_underwater_128_test

- model: LDM 128px, checkpoint `experiments_train/ldm_underwater_128_261113_055052/checkpoint/I500000_E10000` (EMA weights)
- 90 test images from `dataset/UIEB_128/test`, same start noise (seed 44444) for every sampler
- DPM-Solver++ order 2, timesteps `time_uniform`; time = mean over 10 images, batch 1

| Sampler | Steps (NFE) | PSNR (dB) | SSIM | ms / image | Speed-up vs DDIM-paper |
|---|---|---|---|---|---|
| DDPM | 2000 | 19.78 ± 2.53 | 0.7409 | 15891.0 | 0.01x |
| DDIM-paper | 10 | 19.81 ± 2.53 | 0.7421 | 86.7 | 1.00x |
| DDIM | 50 | 19.81 ± 2.54 | 0.7419 | 399.7 | 0.22x |
| DDIM | 20 | 19.81 ± 2.54 | 0.7420 | 165.2 | 0.52x |
| DDIM | 10 | 19.81 ± 2.53 | 0.7421 | 86.8 | 1.00x |
| DDIM | 5 | 19.80 ± 2.53 | 0.7420 | 47.7 | 1.82x |
| DDIM | 4 | 19.80 ± 2.53 | 0.7419 | 40.0 | 2.17x |
| DPM-Solver++ | 50 | 19.81 ± 2.54 | 0.7419 | 402.3 | 0.22x |
| DPM-Solver++ | 20 | 19.81 ± 2.54 | 0.7420 | 166.1 | 0.52x |
| DPM-Solver++ | 10 | 19.81 ± 2.54 | 0.7421 | 87.2 | 0.99x |
| DPM-Solver++ | 5 | 19.80 ± 2.53 | 0.7419 | 47.9 | 1.81x |
| DPM-Solver++ | 4 | 19.80 ± 2.53 | 0.7418 | 39.8 | 2.18x |
