"""Test-time ensembling (no training): flip ensemble + multi-noise averaging.

For every test image the trained model is run with S noise seeds x {original, mirrored}
input. Outputs (mirrored ones flipped back) are averaged in different combinations:

  plain            1 run   seed 1, no flip          (= the normal result)
  flip             2 runs  seed 1, original + mirror
  seeds2 / seeds4  2/4 runs  seeds 1..k, no flip
  flip+seeds2      4 runs
  flip+seeds4      8 runs

Reads the trained checkpoint only; the model is not changed.

Usage (from the repo root):
  python analysis/test_time_ensemble.py -c config/pixel_test_128.json --gpu 0
  python analysis/test_time_ensemble.py -c config/pixel_test_128.json --gpu "" --num_images 3   # quick CPU check
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

p = argparse.ArgumentParser()
p.add_argument('-c', '--config', default='config/pixel_test_128.json')
p.add_argument('--checkpoint', default=None, help='override resume_state (path without _gen.pth)')
p.add_argument('--no_ema', action='store_true', help='use the normal weights instead of EMA')
p.add_argument('--sampler', default='dpm++', choices=['dpm++', 'ddim', 'ddim_paper'])
p.add_argument('--steps', type=int, default=5)
p.add_argument('--seeds', type=int, default=4)
p.add_argument('--batch', type=int, default=10)
p.add_argument('--num_images', type=int, default=-1)
p.add_argument('--timing_images', type=int, default=10)
p.add_argument('--gpu', default='0', help="GPU id, or '' for CPU")
p.add_argument('--out', default='experiments_sampler')
a = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
os.environ.setdefault('HF_HUB_OFFLINE', '1')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import warnings  # noqa: E402
warnings.filterwarnings('ignore')

import numpy as np  # noqa: E402
import torch  # noqa: E402

import core.metrics as Metrics  # noqa: E402
import model.networks as networks  # noqa: E402
from core.logger import dict_to_nonedict  # noqa: E402
from data.LRHR_dataset import LRHRDataset2  # noqa: E402
from model.dpm_solver import enhance, initial_noise  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
BASE_SEED = 44444  # the seed every earlier test used

# ------------------------------------------------------------------ model (read-only)
cfg = json.load(open(a.config))
cfg['distributed'], cfg['gpu_ids'] = False, None
ckpt = a.checkpoint or cfg['path']['resume_state']
opt = dict_to_nonedict(cfg)
net = networks.define_G(opt)
net.set_new_noise_schedule(opt['model']['beta_schedule']['val'], 'cpu')
missing, unexpected = net.load_state_dict(torch.load(f'{ckpt}_gen.pth', map_location='cpu'), strict=False)
bad = [k for k in list(missing) + list(unexpected) if not k.startswith('style_loss.')]
assert not bad, f'checkpoint mismatch: {bad[:5]}'
use_ema = (not a.no_ema) and os.path.exists(f'{ckpt}_ema.pth')
if use_ema:
    net.denoise_fn.load_state_dict(torch.load(f'{ckpt}_ema.pth', map_location='cpu'), strict=True)
net.set_new_noise_schedule(opt['model']['beta_schedule']['val'], DEV)
net = net.to(DEV).eval()
latent = hasattr(net, 'vae')

dcfg = cfg['datasets']['val']
ds = LRHRDataset2(dcfg['dataroot'], 'img', dcfg['l_resolution'], dcfg['r_resolution'], split='val')
N = len(ds) if a.num_images < 0 else min(a.num_images, len(ds))
names = [os.path.splitext(os.path.basename(ds.hr_path[i]))[0] for i in range(N)]
with torch.no_grad():
    probe = ds[0]['SR'][None].to(DEV)
    shape_one = tuple((net.encode(probe) if latent else probe).shape)

seeds = [BASE_SEED + k for k in range(a.seeds)]
combos = [('plain', 1, False), ('flip', 1, True)]
for k in (2, 4, 8):
    if k <= a.seeds:
        combos += [(f'seeds{k}', k, False), (f'flip+seeds{k}', k, True)]


def noise(idxs, seed):
    # one independent noise per image, generated exactly like the earlier tests (seed per image)
    return torch.cat([initial_noise(shape_one, DEV, seed=seed) for _ in idxs])


@torch.no_grad()
def runs(x, idxs):
    """returns dict (seed, flipped) -> output batch in [-1,1]"""
    out = {}
    for s in seeds:
        out[(s, False)] = enhance(net, x, a.sampler, a.steps, noise=noise(idxs, s))[0]
        out[(s, True)] = torch.flip(enhance(net, torch.flip(x, dims=[3]), a.sampler, a.steps,
                                            noise=noise(idxs, s))[0], dims=[3])
    return out


def combine(out, k, flip):
    parts = [out[(s, False)] for s in seeds[:k]] + ([out[(s, True)] for s in seeds[:k]] if flip else [])
    return torch.stack(parts).mean(0)


# ------------------------------------------------------------------ quality
stamp = datetime.now().strftime('%y%m%d_%H%M%S')
outdir = os.path.join(a.out, f"tta_{cfg['name']}_{stamp}")
os.makedirs(outdir, exist_ok=True)
print(f'model: {"LDM" if latent else "pixel"} {dcfg["r_resolution"]}px | {a.sampler} {a.steps} steps | '
      f'{"EMA" if use_ema else "normal"} weights | {DEV.upper()} | {N} images | out: {outdir}')
per_image = []
t0 = time.time()
for b0 in range(0, N, a.batch):
    idxs = list(range(b0, min(b0 + a.batch, N)))
    items = [ds[i] for i in idxs]
    x = torch.stack([it['SR'] for it in items]).to(DEV)
    out = runs(x, idxs)
    for name, k, flip in combos:
        y = combine(out, k, flip)
        for j, i in enumerate(idxs):
            sr, hr = Metrics.tensor2img(y[j]), Metrics.tensor2img(items[j]['HR'])
            per_image.append(dict(image=names[i], combo=name, runs=k * (2 if flip else 1),
                                  psnr=Metrics.calculate_psnr(sr, hr), ssim=Metrics.calculate_ssim(sr, hr)))
    print(f'  {min(b0 + a.batch, N)}/{N} images  ({time.time() - t0:.0f}s)')

# ------------------------------------------------------------------ timing of one run (batch 1)
T = min(a.timing_images, N)
times = []
with torch.no_grad():
    for j, i in enumerate([0] + list(range(T))):
        x = ds[i]['SR'][None].to(DEV)
        if DEV == 'cuda':
            torch.cuda.synchronize()
        t = time.perf_counter()
        enhance(net, x, a.sampler, a.steps, noise=noise([i], BASE_SEED))
        if DEV == 'cuda':
            torch.cuda.synchronize()
        if j > 0:
            times.append(time.perf_counter() - t)
one_ms = 1000 * float(np.mean(times))

# ------------------------------------------------------------------ summary
summary = []
for name, k, flip in combos:
    rs = [r for r in per_image if r['combo'] == name]
    n_runs = k * (2 if flip else 1)
    summary.append(dict(combo=name, runs=n_runs, psnr=np.mean([r['psnr'] for r in rs]),
                        ssim=np.mean([r['ssim'] for r in rs]), approx_ms=one_ms * n_runs))
base = summary[0]['psnr']
wins = {}
for name, _, _ in combos[1:]:
    plain = {r['image']: r['psnr'] for r in per_image if r['combo'] == 'plain'}
    wins[name] = sum(r['psnr'] > plain[r['image']] for r in per_image if r['combo'] == name)

with open(os.path.join(outdir, 'per_image.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(per_image[0])); w.writeheader(); w.writerows(per_image)
with open(os.path.join(outdir, 'summary.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
lines = ['| Version | Model runs / image | PSNR (dB) | Gain | SSIM | Images improved | ~ms / image |',
         '|---|---|---|---|---|---|---|']
for s in summary:
    imp = '–' if s['combo'] == 'plain' else f"{wins[s['combo']]}/{N}"
    lines.append(f"| {s['combo']} | {s['runs']} | {s['psnr']:.2f} | {s['psnr'] - base:+.2f} | {s['ssim']:.4f} | "
                 f"{imp} | {s['approx_ms']:.0f} |")
open(os.path.join(outdir, 'summary.md'), 'w').write('\n'.join(lines) + '\n')
print('\n' + '\n'.join(lines))
print(f'\nSaved: {outdir}/summary.md, summary.csv, per_image.csv')
