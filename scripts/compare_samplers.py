"""Compare samplers (DDPM / DDIM / DPM-Solver++) on one trained checkpoint.

Same network, same test images, same starting noise for every sampler; only the
sampling rule and number of steps change. Measures PSNR, SSIM, inference time
and network evaluations (NFE), and saves visual comparison grids.

Usage (from the repo root, after training):
    python scripts/compare_samplers.py -c config/pixel_test_128.json
    python scripts/compare_samplers.py -c config/ldm_test_128.json --steps 50 20 10 5 4
    # quick check without the slow 2000-step DDPM reference:
    python scripts/compare_samplers.py -c config/pixel_test_128.json --samplers ddim_paper ddim dpm++

The checkpoint is taken from "resume_state" in the config, or from --checkpoint.
Results go to experiments_sampler/<config name>_<timestamp>/.
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime

p = argparse.ArgumentParser()
p.add_argument('-c', '--config', required=True, help='a *test* config (phase val), e.g. config/pixel_test_128.json')
p.add_argument('--checkpoint', default=None, help='override resume_state (path without _gen.pth)')
p.add_argument('--samplers', nargs='+', default=['ddpm', 'ddim_paper', 'ddim', 'dpm++'])
p.add_argument('--steps', type=int, nargs='+', default=[50, 20, 10, 5, 4])
p.add_argument('--order', type=int, default=2, help='DPM-Solver++ order (1 = DDIM, 2 = recommended)')
p.add_argument('--skip_type', default='time_uniform', choices=['time_uniform', 'time_quadratic', 'logSNR'])
p.add_argument('--num_images', type=int, default=-1, help='-1 = all test images')
p.add_argument('--batch', type=int, default=10, help='batch size for the quality pass')
p.add_argument('--timing_images', type=int, default=10, help='images timed one by one (batch 1)')
p.add_argument('--grid_images', type=int, default=4, help='how many visual comparison grids to save')
p.add_argument('--save_images', action='store_true', help='also save every enhanced image')
p.add_argument('--gpu', default='0', help='GPU id to use (the model needs a GPU)')
p.add_argument('--out', default='experiments_sampler')
p.add_argument('--untrained', action='store_true', help='skip loading weights (code testing only)')
p.add_argument('--no_ema', action='store_true', help='use the regular weights even if EMA weights exist')
a = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu  # must be set before torch is imported

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core.metrics as Metrics  # noqa: E402
import model as Model  # noqa: E402
from core.logger import dict_to_nonedict  # noqa: E402
from data.LRHR_dataset import LRHRDataset2  # noqa: E402
from model.dpm_solver import enhance, initial_noise, resolve  # noqa: E402

# ------------------------------------------------------------------ model + data
cfg = json.loads(''.join(l.split('//')[0] + '\n' for l in open(a.config)))
cfg['phase'], cfg['distributed'] = 'val', False
cfg['gpu_ids'] = [0]  # the one visible GPU selected by --gpu
if not torch.cuda.is_available():
    sys.exit('No GPU visible: the model (its VGG loss module) requires CUDA. Pass --gpu <id>.')
if a.checkpoint:
    cfg['path']['resume_state'] = a.checkpoint
if a.untrained:
    cfg['path']['resume_state'] = None
if a.no_ema and (cfg.get('train') or {}).get('ema_scheduler'):
    cfg['train']['ema_scheduler']['enabled'] = False
ckpt = cfg['path']['resume_state']
if ckpt and not os.path.exists(f'{ckpt}_gen.pth'):
    sys.exit(f'Checkpoint not found: {ckpt}_gen.pth  (set "resume_state" in {a.config} or pass --checkpoint)')
if not ckpt and not a.untrained:
    sys.exit('No checkpoint given. Use --checkpoint, or --untrained for code testing only.')
opt = dict_to_nonedict(cfg)
diffusion = Model.create_model(opt)  # loads the checkpoint exactly like train.py / infer.py
diffusion.set_new_noise_schedule(opt['model']['beta_schedule']['val'], schedule_phase='val')
netG = diffusion.netG.module if hasattr(diffusion.netG, 'module') else diffusion.netG
netG.eval()
dev = netG.betas.device
latent = hasattr(netG, 'vae')
weights = 'EMA' if (ckpt and diffusion.use_ema and os.path.exists(f'{ckpt}_ema.pth')) else 'regular'

dcfg = cfg['datasets']['val']
ds = LRHRDataset2(dcfg['dataroot'], 'img', dcfg['l_resolution'], dcfg['r_resolution'], split='val')
N = len(ds) if a.num_images < 0 else min(a.num_images, len(ds))
names = [os.path.splitext(os.path.basename(ds.hr_path[i]))[0] for i in range(N)]
res = dcfg['r_resolution']

# ------------------------------------------------------------------ runs to compare
runs = []  # (label, sampler, steps)
for s in a.samplers:
    if s in ('ddpm', 'ddim_paper'):
        runs.append(({'ddpm': 'DDPM', 'ddim_paper': 'DDIM-paper'}[s], s, None))
    else:
        for n in a.steps:
            runs.append(({'ddim': 'DDIM', 'dpm++': 'DPM-Solver++'}[s], s, n))


def run_batch(sampler, steps, x_cond, noise):
    return enhance(netG, x_cond, sampler, steps, a.order, a.skip_type, noise=noise)[0]


def noise_for(idxs, shape_one):
    # one independent noise per image, identical to the repo's default sampler (seed 44444 each)
    return torch.cat([initial_noise(shape_one, dev) for _ in idxs])


with torch.no_grad():
    probe = ds[0]['SR'][None].to(dev)
    shape_one = tuple((netG.encode(probe) if latent else probe).shape)

stamp = datetime.now().strftime('%y%m%d_%H%M%S')
out = os.path.join(a.out, f"{cfg['name']}_samplers_{stamp}")
os.makedirs(out, exist_ok=True)
print(f'model: {"LDM" if latent else "pixel"} {res}px | checkpoint: {ckpt} ({weights} weights) | images: {N} | out: {out}')
if ckpt and 'oldcheckpoint' in ckpt:
    print('WARNING: old checkpoint was trained on the test images -> these scores are NOT valid results.')

# ------------------------------------------------------------------ quality pass
per_image, keep = [], defaultdict(dict)  # keep[(label,steps)][i] = uint8 image for grids
refs, inps = {}, {}
for label, sampler, steps in runs:
    _, _, nfe = resolve(sampler, steps, a.skip_type, a.order, netG.alphas_cumprod)
    t0 = time.time()
    for b0 in range(0, N, a.batch):
        idxs = list(range(b0, min(b0 + a.batch, N)))
        items = [ds[i] for i in idxs]
        x_cond = torch.stack([it['SR'] for it in items]).to(dev)
        out_imgs = run_batch(sampler, steps, x_cond, noise_for(idxs, shape_one))
        for k, i in enumerate(idxs):
            sr = Metrics.tensor2img(out_imgs[k])
            if i not in refs:
                refs[i], inps[i] = Metrics.tensor2img(items[k]['HR']), Metrics.tensor2img(items[k]['SR'])
            per_image.append(dict(image=names[i], sampler=label, steps=nfe,
                                  psnr=Metrics.calculate_psnr(sr, refs[i]), ssim=Metrics.calculate_ssim(sr, refs[i])))
            if i < a.grid_images:
                keep[(label, nfe)][i] = sr
            if a.save_images:
                d = os.path.join(out, 'images', f'{label}_{nfe}')
                os.makedirs(d, exist_ok=True)
                Metrics.save_img(sr, os.path.join(d, f'{names[i]}.png'))
    rows = [r for r in per_image if r['sampler'] == label and r['steps'] == nfe]
    print(f'  {label:13s} {nfe:5d} steps: PSNR {np.mean([r["psnr"] for r in rows]):6.2f} dB | '
          f'SSIM {np.mean([r["ssim"] for r in rows]):.4f}   ({time.time() - t0:.0f}s)')

# ------------------------------------------------------------------ timing pass (batch 1)
timing = {}
T = min(a.timing_images, N)
print(f'timing on {T} images, batch size 1 ...')
with torch.no_grad():
    for label, sampler, steps in runs:
        _, _, nfe = resolve(sampler, steps, a.skip_type, a.order, netG.alphas_cumprod)
        times = []
        for j, i in enumerate([0] + list(range(T))):  # first call = warm-up, not counted
            x_cond = ds[i]['SR'][None].to(dev)
            noise = noise_for([i], shape_one)
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            run_batch(sampler, steps, x_cond, noise)
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            if j > 0:
                times.append(time.perf_counter() - t0)
            if sampler == 'ddpm' and j >= 3:  # 2000 steps is slow: 3 timed images is enough
                break
        timing[(label, nfe)] = 1000 * float(np.mean(times))

# ------------------------------------------------------------------ summary
summary = []
for label, sampler, steps in runs:
    _, _, nfe = resolve(sampler, steps, a.skip_type, a.order, netG.alphas_cumprod)
    rows = [r for r in per_image if r['sampler'] == label and r['steps'] == nfe]
    summary.append(dict(sampler=label, steps=nfe, psnr=np.mean([r['psnr'] for r in rows]),
                        psnr_std=np.std([r['psnr'] for r in rows]), ssim=np.mean([r['ssim'] for r in rows]),
                        ms_per_image=timing[(label, nfe)]))
base = next((s['ms_per_image'] for s in summary if s['sampler'] == 'DDIM-paper'), None)
for s in summary:
    s['speedup_vs_paper'] = base / s['ms_per_image'] if base else float('nan')

with open(os.path.join(out, 'per_image.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(per_image[0])); w.writeheader(); w.writerows(per_image)
with open(os.path.join(out, 'summary.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
md = [f'# Sampler comparison: {cfg["name"]}', '',
      f'- model: {"LDM" if latent else "pixel"} {res}px, checkpoint `{ckpt}` ({weights} weights)',
      f'- {N} test images from `{dcfg["dataroot"]}`, same start noise (seed 44444) for every sampler',
      f'- DPM-Solver++ order {a.order}, timesteps `{a.skip_type}`; time = mean over {T} images, batch 1', '',
      '| Sampler | Steps (NFE) | PSNR (dB) | SSIM | ms / image | Speed-up vs DDIM-paper |',
      '|---|---|---|---|---|---|']
for s in summary:
    md.append(f"| {s['sampler']} | {s['steps']} | {s['psnr']:.2f} ± {s['psnr_std']:.2f} | {s['ssim']:.4f} | "
              f"{s['ms_per_image']:.1f} | {s['speedup_vs_paper']:.2f}x |")
open(os.path.join(out, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md[6:]))

# ------------------------------------------------------------------ visual grids
try:
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
except OSError:
    font = ImageFont.load_default()
tile = max(res, 192)


def labelled(img, text):
    im = Image.fromarray(img).resize((tile, tile), Image.BICUBIC)
    canvas = Image.new('RGB', (tile, tile + 36), 'white')
    canvas.paste(im, (0, 36))
    ImageDraw.Draw(canvas).multiline_text((4, 1), text, fill='black', font=font, spacing=1)
    return canvas


os.makedirs(os.path.join(out, 'grids'), exist_ok=True)
psnr_of = {(r['image'], r['sampler'], r['steps']): r['psnr'] for r in per_image}
for i in range(min(a.grid_images, N)):
    rows = [[labelled(inps[i], 'Input (underwater)'), labelled(refs[i], 'Reference')]]
    for label in ['DDPM', 'DDIM-paper']:
        for (lb, nfe), imgs in keep.items():
            if lb == label:
                rows[0].append(labelled(imgs[i], f'{lb} {nfe}\n{psnr_of[(names[i], lb, nfe)]:.2f} dB'))
    for label in ['DDIM', 'DPM-Solver++']:
        row = [labelled(imgs[i], f'{lb} {nfe} steps\n{psnr_of[(names[i], lb, nfe)]:.2f} dB')
               for (lb, nfe), imgs in keep.items() if lb == label]
        if row:
            rows.append(row)
    W, H = max(len(r) for r in rows) * tile, len(rows) * (tile + 36)
    grid = Image.new('RGB', (W, H), 'white')
    for ri, r in enumerate(rows):
        for ci, im in enumerate(r):
            grid.paste(im, (ci * tile, ri * (tile + 36)))
    grid.save(os.path.join(out, 'grids', f'{names[i]}.png'))

# ------------------------------------------------------------------ optional plot
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for label in ['DDIM', 'DPM-Solver++']:
        pts = sorted((s['steps'], s['psnr'], s['ms_per_image']) for s in summary if s['sampler'] == label)
        if pts:
            ax[0].plot([x[0] for x in pts], [x[1] for x in pts], 'o-', label=label)
            ax[1].plot([x[0] for x in pts], [x[2] for x in pts], 'o-', label=label)
    for s in summary:
        if s['sampler'] in ('DDIM-paper', 'DDPM') and s['steps'] <= max(a.steps):
            ax[0].plot(s['steps'], s['psnr'], '*', ms=12, label=s['sampler'])
    ax[0].set(xlabel='sampling steps', ylabel='PSNR (dB)', xscale='log'); ax[0].legend()
    ax[1].set(xlabel='sampling steps', ylabel='ms / image', xscale='log'); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, 'psnr_time_vs_steps.png'), dpi=150)
except ImportError:
    print('(matplotlib not installed: skipped the plot; summary.csv has the numbers)')
print(f'\nSaved: {out}/summary.md, summary.csv, per_image.csv, grids/')
