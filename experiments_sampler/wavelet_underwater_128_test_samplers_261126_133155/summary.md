# Sampler comparison: wavelet_underwater_128_test

- model: LDM 128px, checkpoint `experiments_train/wavelet_underwater_128_261125_101322/checkpoint/I500000_E10000` (EMA weights)
- 90 test images from `dataset/UIEB_128/test`, same start noise (seed 44444) for every sampler
- DPM-Solver++ order 2, timesteps `time_uniform`; time = mean over 10 images, batch 1

| Sampler | Steps (NFE) | PSNR (dB) | SSIM | ms / image | Speed-up vs DDIM-paper |
|---|---|---|---|---|---|
| DDIM-paper | 10 | 23.76 ± 4.13 | 0.9251 | 81.1 | 1.00x |
| DDIM | 50 | 23.85 ± 4.28 | 0.9254 | 324.8 | 0.25x |
| DDIM | 20 | 23.83 ± 4.22 | 0.9255 | 136.1 | 0.60x |
| DDIM | 10 | 23.81 ± 4.18 | 0.9255 | 71.8 | 1.13x |
| DDIM | 5 | 23.80 ± 4.14 | 0.9257 | 41.4 | 1.96x |
| DDIM | 4 | 23.80 ± 4.13 | 0.9259 | 36.8 | 2.20x |
| DPM-Solver++ | 50 | 23.86 ± 4.31 | 0.9253 | 321.7 | 0.25x |
| DPM-Solver++ | 20 | 23.84 ± 4.25 | 0.9252 | 136.4 | 0.59x |
| DPM-Solver++ | 10 | 23.81 ± 4.18 | 0.9251 | 71.3 | 1.14x |
| DPM-Solver++ | 5 | 23.77 ± 4.13 | 0.9252 | 40.7 | 1.99x |
| DPM-Solver++ | 4 | 23.75 ± 4.09 | 0.9254 | 34.0 | 2.38x |
