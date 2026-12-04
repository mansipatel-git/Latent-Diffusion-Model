# Sampler comparison: ldm_underwater_256_test

- model: LDM 256px, checkpoint `experiments_train/ldm_underwater_128_261113_055052/checkpoint/I500000_E10000` (EMA weights)
- 90 test images from `dataset/UIEB_256/test`, same start noise (seed 44444) for every sampler
- DPM-Solver++ order 2, timesteps `time_uniform`; time = mean over 10 images, batch 1

| Sampler | Steps (NFE) | PSNR (dB) | SSIM | ms / image | Speed-up vs DDIM-paper |
|---|---|---|---|---|---|
| DDIM-paper | 10 | 19.46 ± 2.57 | 0.7222 | 105.0 | 1.00x |
| DPM-Solver++ | 10 | 19.46 ± 2.56 | 0.7220 | 104.9 | 1.00x |
| DPM-Solver++ | 5 | 19.48 ± 2.57 | 0.7223 | 60.2 | 1.74x |
| DPM-Solver++ | 4 | 19.48 ± 2.57 | 0.7227 | 50.6 | 2.08x |
