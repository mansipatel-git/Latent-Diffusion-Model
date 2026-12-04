# Sampler comparison: pixel_underwater_256_test

- model: pixel 256px, checkpoint `experiments_train/pixel_underwater_128_261112_070147/checkpoint/I500000_E10000` (EMA weights)
- 90 test images from `dataset/UIEB_256/test`, same start noise (seed 44444) for every sampler
- DPM-Solver++ order 2, timesteps `time_uniform`; time = mean over 10 images, batch 1

| Sampler | Steps (NFE) | PSNR (dB) | SSIM | ms / image | Speed-up vs DDIM-paper |
|---|---|---|---|---|---|
| DDIM-paper | 10 | 24.42 ± 5.10 | 0.9172 | 85.6 | 1.00x |
| DPM-Solver++ | 10 | 24.46 ± 5.19 | 0.9172 | 86.3 | 0.99x |
| DPM-Solver++ | 5 | 24.45 ± 5.18 | 0.9172 | 44.4 | 1.93x |
| DPM-Solver++ | 4 | 24.43 ± 5.17 | 0.9173 | 36.2 | 2.36x |
