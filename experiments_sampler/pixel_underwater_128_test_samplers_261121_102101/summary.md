# Sampler comparison: pixel_underwater_128_test

- model: pixel 128px, checkpoint `experiments_train/pixel_underwater_128_261112_070147/checkpoint/I500000_E10000` (EMA weights)
- 90 test images from `dataset/UIEB_128/test`, same start noise (seed 44444) for every sampler
- DPM-Solver++ order 2, timesteps `time_uniform`; time = mean over 10 images, batch 1

| Sampler | Steps (NFE) | PSNR (dB) | SSIM | ms / image | Speed-up vs DDIM-paper |
|---|---|---|---|---|---|
| DDPM | 2000 | 24.80 ± 5.54 | 0.9225 | 15613.0 | 0.00x |
| DDIM-paper | 10 | 24.80 ± 5.06 | 0.9260 | 78.0 | 1.00x |
| DDIM | 50 | 24.90 ± 5.13 | 0.9264 | 386.6 | 0.20x |
| DDIM | 20 | 24.89 ± 5.11 | 0.9266 | 155.7 | 0.50x |
| DDIM | 10 | 24.86 ± 5.06 | 0.9269 | 78.5 | 0.99x |
| DDIM | 5 | 24.82 ± 4.97 | 0.9275 | 40.0 | 1.95x |
| DDIM | 4 | 24.79 ± 4.93 | 0.9276 | 32.3 | 2.42x |
| DPM-Solver++ | 50 | 24.90 ± 5.14 | 0.9264 | 387.3 | 0.20x |
| DPM-Solver++ | 20 | 24.91 ± 5.13 | 0.9266 | 158.2 | 0.49x |
| DPM-Solver++ | 10 | 24.91 ± 5.13 | 0.9267 | 79.6 | 0.98x |
| DPM-Solver++ | 5 | 24.90 ± 5.09 | 0.9273 | 40.0 | 1.95x |
| DPM-Solver++ | 4 | 24.85 ± 5.06 | 0.9272 | 32.3 | 2.41x |
