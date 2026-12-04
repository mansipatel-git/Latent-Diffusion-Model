# DPM-Solver++ fast sampler

A training-free alternative sampler. It uses the same trained network, which
predicts the noise ε, and the same 2000-step linear noise schedule. Only the
reverse-time update rule and the number of steps change, so it works with any
checkpoint, pixel or LDM.

| Sampler (`type`) | What it is | Steps (= network calls) |
|---|---|---|
| `ddpm` | Ancestral DDPM, stochastic: the quality reference | 2000 |
| `ddim_paper` | Deterministic DDIM on the paper's searched timesteps. **This is the repo default, and the output is unchanged.** | 10 |
| `ddim` | Deterministic DDIM on N evenly spaced timesteps | N |
| `dpm++` | **DPM-Solver++ (2M)**, 2nd-order multistep (Lu et al., 2022) | N |

DPM-Solver++ works with the clean-image prediction `x0 = (x_t − σ_t·ε)/α_t`. Its
first-order version is exactly DDIM. The second-order version reuses the
previous step's prediction to correct each step at no extra network cost. The
final step jumps to clean data, like the repo's DDIM.

## Files
| File | Purpose |
|---|---|
| `model/dpm_solver/sampler.py` | All samplers: `enhance()` (batch API), `super_resolution()` (drop-in for testing), timestep spacing |
| `model/model.py` | `DDPM.test()` uses the sampler chosen in the config. With no `sampler` block, or `ddim_paper`, the original code path runs. |
| `scripts/compare_samplers.py` | Runs every sampler and step count on one checkpoint and reports PSNR, SSIM, ms/image, grids and CSVs |
| `config/{pixel,ldm}_test_*.json` | Contain a `"sampler"` block (default `ddim_paper`) |

## Usage (from the repo root, after training)
**1. Full comparison (recommended for the report):**
```bash
P=~/Mansi/BTP/venv_underwater/bin/python
# set "resume_state" in the test config to the new checkpoint first
$P scripts/compare_samplers.py -c config/pixel_test_128.json --gpu 0
$P scripts/compare_samplers.py -c config/ldm_test_128.json   --gpu 0
# faster, without the 2000-step DDPM reference:
$P scripts/compare_samplers.py -c config/pixel_test_128.json --samplers ddim_paper ddim dpm++
```
Options:
- `--steps 50 20 10 5 4` (default)
- `--order 2`
- `--skip_type time_uniform|time_quadratic|logSNR`
- `--num_images` (default: all 90)
- `--timing_images 10`
- `--grid_images 4`
- `--save_images` saves every enhanced image
- `--checkpoint <path without _gen.pth>`

Output goes to `experiments_sampler/<config name>_samplers_<timestamp>/`:
- `summary.md` / `summary.csv`: mean PSNR ± std, SSIM, ms/image, speed-up vs the paper's sampler
- `per_image.csv`: every image × sampler
- `grids/<image>.png`: input | reference | DDPM | DDIM-paper, then a DDIM row and a DPM-Solver++ row at each step count, each labelled with its PSNR
- `psnr_time_vs_steps.png`, only if matplotlib is installed

**2. Use DPM-Solver++ in the normal test run.** In the test config set:
```json
"sampler": {"type": "dpm++", "steps": 5, "order": 2, "skip_type": "time_uniform"}
```
then run `$P train.py -p val -c config/pixel_test_128.json` as usual.

## Fair-comparison rules built into the script
- The same 90 test images, the same network and the **same starting noise** per
  image (seed 44444, identical to the repo default) for every sampler.
- Quality is measured in batches. Time is measured one image at a time, after a
  warm-up run, with GPU synchronisation. For the LDM, time includes VAE encode
  and decode.
- **Run timing when the GPU is not shared.** Other jobs on the GPU make the
  ms/image numbers noisy.
- DDPM is stochastic (seeded). Every other sampler is deterministic.

## Verification (done 2026-11-11, no training)
1. **`ddim` equals the repo's DDIM:** with the paper's steps, outputs match the
   original sampler to 5e-6 (0.001 grey levels) with TF32 off. With TF32 on, the
   GPU default, they differ by at most 0.36 grey levels of GPU rounding noise.
2. **Order of accuracy on an analytic test** (Gaussian data, exact solution
   known; 5 → 160 steps):
   - DDIM error halves per doubling of steps, so it is 1st order.
   - DPM-Solver++ error falls ~3.8× per doubling, so it is 2nd order. It is about 8× more accurate than DDIM at 10 steps.
3. **End to end:** the comparison script ran on the pixel model (old checkpoint)
   and on the LDM 128 model (untrained weights). `model.test()` was checked with
   all four sampler types.

The old checkpoint (`oldcheckpoint_underwater_261105_192016`) was trained on the
test images, so its scores are **not valid results**. Use the retrained
checkpoints for the report.
