"""No-reference underwater quality (UIQM, UCIQE) for all four models — no training.

Enhances every image in a folder with the four trained models and scores the input,
each model's output and (optionally) the reference with:
  UIQM  (Panetta et al., IEEE JOE 2016)  = 0.0282·UICM + 0.2953·UISM + 3.5753·UIConM   (colour, sharpness, contrast)
  UCIQE (Yang & Sowmya, IEEE TIP 2015)   = 0.4680·σ_chroma + 0.2745·con_L + 0.2576·μ_saturation
Higher is better for both. Implementations differ between papers, so compare numbers
inside this table, not with other papers' absolute values.

Usage (from the repo root):
  python analysis/eval_noref.py --gpu 0                                   # 90 UIEB test images (+ references)
  python analysis/eval_noref.py --gpu 0 --input_dir dataset/UIEB_C60 --ref_dir ""   # challenging-60 (no references)
  python analysis/eval_noref.py --gpu "" --num_images 3                   # quick CPU check
The trained checkpoints are only read; nothing in the project is changed.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime

p = argparse.ArgumentParser()
p.add_argument('--input_dir', default='dataset/UIEB_128/test/sr_16_128')
p.add_argument('--ref_dir', default='dataset/UIEB_128/test/hr_128', help="'' if there are no references")
p.add_argument('--models', nargs='+', default=['baseline', 'best', 'vae', 'wavelet'])
p.add_argument('--num_images', type=int, default=-1)
p.add_argument('--grid_images', type=int, default=6)
p.add_argument('--gpu', default='0', help="GPU id, or '' for CPU")
p.add_argument('--out', default='experiments_sampler')
p.add_argument('--tag', default='')
a = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import warnings  # noqa: E402
warnings.filterwarnings('ignore')
import logging  # noqa: E402
logging.disable(logging.WARNING)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy import ndimage  # noqa: E402
from skimage.color import rgb2lab  # noqa: E402

import model.networks as networks  # noqa: E402
from core.logger import dict_to_nonedict  # noqa: E402
from model.dpm_solver import enhance, initial_noise  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
SIZE = 128


# ================================================================== metrics
def _trimmed_mean_var(x, alpha=0.1):
    x = np.sort(x.ravel()); k = len(x)
    lo, hi = int(math.ceil(alpha * k)), int(math.floor(alpha * k))
    core = x[lo:k - hi]
    mu = core.mean()
    return mu, ((x - mu) ** 2).mean()


def _uicm(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mu_rg, s_rg = _trimmed_mean_var(r - g)
    mu_yb, s_yb = _trimmed_mean_var((r + g) / 2 - b)
    return -0.0268 * math.sqrt(mu_rg ** 2 + mu_yb ** 2) + 0.1586 * math.sqrt(s_rg + s_yb)


def _blocks(x, w):
    k1, k2 = x.shape[1] // w, x.shape[0] // w
    x = x[:k2 * w, :k1 * w]
    return x.reshape(k2, w, k1, w, *x.shape[2:]).swapaxes(1, 2).reshape(k2 * k1, -1), k1 * k2


def _eme(x, w=10):
    blk, n = _blocks(x, w)
    mx, mn = blk.max(1), blk.min(1)
    ok = (mn > 0) & (mx > 0)
    return 2.0 / n * np.log(mx[ok] / mn[ok]).sum()


def _uism(img):
    out = 0.0
    for c, lam in zip(range(3), (0.299, 0.587, 0.114)):
        ch = img[..., c]
        mag = np.hypot(ndimage.sobel(ch, 0), ndimage.sobel(ch, 1))
        mag = mag * (255.0 / mag.max()) if mag.max() > 0 else mag
        out += lam * _eme(mag * ch, 10)
    return out


def _uiconm(img, w=10):
    blk, n = _blocks(img, w)
    mx, mn = blk.max(1), blk.min(1)
    top, bot = mx - mn, mx + mn
    ok = (top > 0) & (bot > 0)
    r = top[ok] / bot[ok]
    return -1.0 / n * (r * np.log(r)).sum()


def uiqm(img_u8):
    x = img_u8.astype(np.float64)
    return 0.0282 * _uicm(x) + 0.2953 * _uism(x) + 3.5753 * _uiconm(x)


def uciqe(img_u8):
    lab = rgb2lab(img_u8)
    L = lab[..., 0] / 100.0
    chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2) / 100.0
    sigma_c = chroma.std()
    flat = np.sort(L.ravel()); k = max(1, int(round(0.01 * flat.size)))
    con_l = flat[-k:].mean() - flat[:k].mean()
    sat = chroma / np.maximum(np.sqrt(chroma ** 2 + L ** 2), 1e-6)
    return 0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * sat.mean()


# ================================================================== models (read-only)
def load(cfg_path, use_ema):
    c = json.load(open(cfg_path)); c['distributed'], c['gpu_ids'] = False, None
    opt = dict_to_nonedict(c); ckpt = opt['path']['resume_state']
    if not ckpt or '<' in ckpt or not os.path.exists(f'{ckpt}_gen.pth'):
        sys.exit(f'{cfg_path}: resume_state "{ckpt}" is not a trained checkpoint')
    net = networks.define_G(opt)
    net.set_new_noise_schedule(opt['model']['beta_schedule']['val'], 'cpu')
    miss, unexp = net.load_state_dict(torch.load(f'{ckpt}_gen.pth', map_location='cpu'), strict=False)
    bad = [k for k in list(miss) + list(unexp) if not k.startswith('style_loss.')]
    assert not bad, f'{ckpt}: {bad[:5]}'
    if use_ema:
        net.denoise_fn.load_state_dict(torch.load(f'{ckpt}_ema.pth', map_location='cpu'), strict=True)
    net.set_new_noise_schedule(opt['model']['beta_schedule']['val'], DEV)
    return net.to(DEV).eval()


SPECS = {  # name: (label, config, EMA?, sampler, steps)
    'baseline': ('Baseline DM', 'config/pixel_test_128.json', False, 'ddim_paper', 10),
    'best': ('DM + EMA + DPM++', 'config/pixel_test_128.json', True, 'dpm++', 5),
    'vae': ('VAE-LDM + EMA + DPM++', 'config/ldm_test_128.json', True, 'dpm++', 5),
    'wavelet': ('Wavelet + EMA + DPM++', 'config/wavelet_test_128.json', True, 'dpm++', 5),
}

names = sorted(f for f in os.listdir(a.input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')))
if a.num_images > 0:
    names = names[:a.num_images]
has_ref = bool(a.ref_dir) and os.path.isdir(a.ref_dir)
stamp = datetime.now().strftime('%y%m%d_%H%M%S')
tag = a.tag or os.path.basename(os.path.normpath(a.input_dir if 'UIEB_128' not in a.input_dir else 'uieb_test90'))
outdir = os.path.join(a.out, f'noref_{tag}_{stamp}')
os.makedirs(outdir, exist_ok=True)
print(f'{len(names)} images from {a.input_dir} | references: {"yes" if has_ref else "no"} | {DEV.upper()} | out: {outdir}')


def load_img(path):
    return Image.open(path).convert('RGB').resize((SIZE, SIZE), Image.BICUBIC)


def to_u8(t):
    return ((t[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)


rows, keep = [], {}
inputs = {n: np.asarray(load_img(os.path.join(a.input_dir, n))) for n in names}
for n in names:
    rows.append(dict(image=n, method='Input (no enhancement)', uiqm=uiqm(inputs[n]), uciqe=uciqe(inputs[n])))
    if has_ref:
        r = np.asarray(load_img(os.path.join(a.ref_dir, n)))
        rows.append(dict(image=n, method='Reference', uiqm=uiqm(r), uciqe=uciqe(r)))
        keep.setdefault('Reference', {})[n] = r
keep['Input (no enhancement)'] = inputs

for m in a.models:
    label, cfg, ema, sampler, steps = SPECS[m]
    t0 = time.time()
    net = load(cfg, ema)
    os.makedirs(os.path.join(outdir, 'images', m), exist_ok=True)
    keep[label] = {}
    with torch.no_grad():
        for n in names:
            x = torch.from_numpy(inputs[n].astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(DEV)
            shape = tuple((net.encode(x) if hasattr(net, 'vae') else x).shape)
            y = to_u8(enhance(net, x, sampler, steps, noise=initial_noise(shape, DEV))[0])
            Image.fromarray(y).save(os.path.join(outdir, 'images', m, os.path.splitext(n)[0] + '.png'))
            rows.append(dict(image=n, method=label, uiqm=uiqm(y), uciqe=uciqe(y)))
            keep[label][n] = y
    del net
    if DEV == 'cuda':
        torch.cuda.empty_cache()
    print(f'  {label:24s} done ({time.time() - t0:.0f}s)')

# ------------------------------------------------------------------ summary
order = ['Input (no enhancement)'] + [SPECS[m][0] for m in a.models] + (['Reference'] if has_ref else [])
lines = ['| Method | UIQM ↑ | UCIQE ↑ |', '|---|---|---|']
summary = []
for meth in order:
    rs = [r for r in rows if r['method'] == meth]
    s = dict(method=meth, uiqm=np.mean([r['uiqm'] for r in rs]), uciqe=np.mean([r['uciqe'] for r in rs]))
    summary.append(s)
    lines.append(f"| {meth} | {s['uiqm']:.3f} | {s['uciqe']:.4f} |")
with open(os.path.join(outdir, 'per_image.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(os.path.join(outdir, 'summary.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
open(os.path.join(outdir, 'summary.md'), 'w').write('\n'.join(lines) + '\n')
print('\n' + '\n'.join(lines))

# ------------------------------------------------------------------ visual grid
try:
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
except OSError:
    font = ImageFont.load_default()
T, H = 192, 40
cols = order
g = Image.new('RGB', (len(cols) * T, H + min(a.grid_images, len(names)) * T), 'white')
d = ImageDraw.Draw(g)
for ci, c in enumerate(cols):
    d.multiline_text((ci * T + 4, 3), c.replace(' + ', ' +\n', 1) if len(c) > 22 else c, fill='black', font=font)
for ri, n in enumerate(names[:a.grid_images]):
    for ci, c in enumerate(cols):
        g.paste(Image.fromarray(keep[c][n]).resize((T, T), Image.BICUBIC), (ci * T, H + ri * T))
g.save(os.path.join(outdir, 'grid.png'))
print(f'\nSaved: {outdir}/summary.md, summary.csv, per_image.csv, grid.png, images/')
