# EMA (exponential moving average) weights

During training, a smoothed copy of the UNet weights is kept:

```
step < step_start_ema :  ema = model                         (warm-up: copy)
afterwards           :  ema = 0.9999 * ema + 0.0001 * model  (every update_ema_every steps)
```

The EMA copy averages over roughly the last 10,000 steps, which removes the
step-to-step noise of the optimizer. Diffusion models almost always produce
cleaner and more stable images with EMA weights. Only the trainable UNet
(10.71M parameters) is averaged. The frozen VAE and unused VGG are not.

## Switching it on or off
In the config: `"train": {"ema_scheduler": {"enabled": true, "step_start_ema": 5000, "update_ema_every": 1, "ema_decay": 0.9999}}`

- **On** in: `pixel_*_128.json`, `ldm_*_128.json`, `ldm_*_256.json`.
- **Off** in the old configs (`underwater.json`, `test_*underwater.json`), which
  have no `enabled` flag, so their behaviour is unchanged.

## What happens
| When | With EMA enabled |
|---|---|
| Training | The EMA copy is updated after every optimizer step. It is never trained directly and is not in the optimizer |
| Validation during training | Images are generated with the **EMA** weights |
| Checkpoint save | An extra file, `I<iter>_E<epoch>_ema.pth` (~43 MB), is saved next to `_gen.pth` and `_opt.pth` |
| Resume training | Both the model and the EMA copy are restored, and EMA continues from the right step |
| Testing (`train.py -p val`, `infer.py`, `compare_samplers.py`) | The **EMA** weights are loaded automatically. If there is no `_ema.pth` (e.g. old checkpoints), the regular weights are used, with a warning |

**EMA vs no EMA from the same training run** (useful for the report):
```bash
python scripts/compare_samplers.py -c config/pixel_test_128.json            # EMA weights
python scripts/compare_samplers.py -c config/pixel_test_128.json --no_ema   # regular weights
```

## Verification (2026-11-12, 27/27 checks, no training run)
- **The update rule is exact:** warm-up copies, then `ema = d·ema + (1−d)·model`.
- **The EMA copy stays out of training:** it is frozen and not in the optimizer.
- **Sampling uses EMA:** `test()` samples with EMA, then restores the training
  weights and train mode, for every sampler (default, DDIM, DPM-Solver++, DDPM).
- **Checkpoints round-trip:**
  - save writes the `_ema.pth` file
  - testing loads the EMA weights, and `--no_ema` loads the regular ones
  - resuming restores both copies
  - old checkpoints still load
- **Both models work:** pixel and LDM.
