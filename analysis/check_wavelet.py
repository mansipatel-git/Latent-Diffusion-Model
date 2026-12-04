import json, os, sys, time, warnings, logging
warnings.filterwarnings('ignore'); logging.disable(logging.WARNING)
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
import torch, torch.nn as nn, numpy as np
sys.path.insert(0, '.')
from core.logger import dict_to_nonedict
import model.networks as networks
from model.wavelet import HaarTransform
from model.dpm_solver import enhance
from data.LRHR_dataset import LRHRDataset2
P, F = [], []
def check(c, m): (P if c else F).append(m); print('  PASS' if c else '  FAIL', m)
def cfg(f):
    c = json.load(open(f)); c['distributed'], c['gpu_ids'] = False, None; return dict_to_nonedict(c)
def unet_params(net): return sum(p.numel() for p in net.denoise_fn.parameters())

print('== 1. Haar transform is exactly reversible')
h = HaarTransform()
x = torch.rand(4, 3, 128, 128) * 2 - 1
z = h.encode(x)
check(tuple(z.shape) == (4, 12, 64, 64), f'shape 4x3x128x128 -> {tuple(z.shape)}')
check(z.abs().max() <= 1.0 + 1e-6, f'all bands stay in [-1, 1] (max |value| {z.abs().max():.3f})')
err = (h.decode(z) - x).abs().max().item()
check(err < 1e-5, f'decode(encode(x)) == x on random images (max error {err:.1e})')
ds = LRHRDataset2('dataset/UIEB_128/test', 'img', 16, 128, split='val')
xr = torch.stack([ds[i]['HR'] for i in range(8)])
err = (h.decode(h.encode(xr)) - xr).abs().max().item()
check(err < 1e-5, f'decode(encode(x)) == x on 8 real UIEB images (max error {err:.1e}, i.e. {err * 127.5:.5f} grey levels)')

print('== 2. Existing models are unchanged')
pix = networks.define_G(cfg('config/pixel_train_128.json'))
check(type(pix).__name__ == 'GaussianDiffusion' and unet_params(pix) == 10705563,
      f'pixel config -> {type(pix).__name__}, UNet {unet_params(pix):,} params (same as before)')
ldm = networks.define_G(cfg('config/ldm_train_128.json'))
check(type(ldm).__name__ == 'LatentGaussianDiffusion' and type(ldm.vae).__name__ == 'FrozenVAE' and unet_params(ldm) == 10718056,
      f'VAE-LDM config -> {type(ldm).__name__} + {type(ldm.vae).__name__}, UNet {unet_params(ldm):,} params (same as before)')

print('== 3. New wavelet model')
wopt = cfg('config/wavelet_train_128.json')
wav = networks.define_G(wopt)
check(type(wav).__name__ == 'LatentGaussianDiffusion' and type(wav.vae).__name__ == 'HaarTransform',
      f'wavelet config -> {type(wav).__name__} + {type(wav.vae).__name__}, UNet {unet_params(wav):,} params')
wav.set_new_noise_schedule(wopt['model']['beta_schedule']['train'], 'cpu')
wav.loss_func = nn.L1Loss()   # (on GPU the training code sets this itself)
tr = LRHRDataset2('dataset/UIEB_128/train', 'img', 16, 128, split='train')
batch = {k: torch.stack([tr[i][k] for i in range(2)]) for k in ['SR', 'HR', 'style']}
loss = wav(batch, flag=None); loss.backward()
g = [p.grad for p in wav.denoise_fn.parameters()]
check(torch.isfinite(loss) and all(x is not None for x in g), f'training loss computes and back-propagates (loss {loss.item():.3f})')
wav.zero_grad(); wav.eval(); wav.set_new_noise_schedule(wopt['model']['beta_schedule']['val'], 'cpu')
out = enhance(wav, ds[0]['SR'][None], 'dpm++', 5)[0]
check(tuple(out.shape) == (1, 3, 128, 128) and out.abs().max() <= 1, f'DPM-Solver++ 5 steps -> enhanced image {tuple(out.shape)} (untrained, so not meaningful yet)')

print('== 4. Rough speed estimate on CPU (one training step, batch 4)')
def step_time(net, opt):
    net.train(); net.set_new_noise_schedule(opt['model']['beta_schedule']['train'], 'cpu'); net.loss_func = nn.L1Loss()
    b = {k: torch.stack([tr[i][k] for i in range(4)]) for k in ['SR', 'HR', 'style']}
    ts = []
    for _ in range(3):
        t = time.perf_counter(); l = net(b, flag=None); l.backward(); net.zero_grad(); ts.append(time.perf_counter() - t)
    return min(ts)
tp, tw = step_time(pix, cfg('config/pixel_train_128.json')), step_time(wav, wopt)
print(f'  pixel model {tp:.2f}s, wavelet model {tw:.2f}s per step -> wavelet about {tp / tw:.1f}x faster (CPU estimate; GPU ratio may differ)')
print(f'\nSUMMARY: {len(P)} pass, {len(F)} fail')
