"""VAE ceiling test: the best PSNR/SSIM ANY latent diffusion model can reach.

An LDM's output always passes through the VAE decoder, so it can never be more
accurate than encode->decode of the perfect answer. This script measures that
upper bound on the test references, plus the 'do nothing' floor
(underwater input vs reference) for context. It also reports latent statistics
so the scale_factor in the LDM config can be checked.

Usage (from the repo root, after prepare_uieb_resized.py):
    CUDA_VISIBLE_DEVICES=0 python scripts/vae_ceiling.py --res 128 256
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.metrics import calculate_psnr, calculate_ssim  # noqa: E402
from model.latent import FrozenVAE  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--res', type=int, nargs='+', default=[128, 256])
p.add_argument('--split', default='test')
p.add_argument('--pretrained', default='stabilityai/sd-vae-ft-mse')
p.add_argument('--subfolder', default=None, help="e.g. 'vae' for --pretrained black-forest-labs/FLUX.1-schnell")
a = p.parse_args()

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
vae = FrozenVAE(a.pretrained, subfolder=a.subfolder)
print(f'VAE {a.pretrained}{"/" + a.subfolder if a.subfolder else ""}: {vae.downsample}x downsampling, '
      f'{vae.latent_channels} latent channels, scale_factor {vae.scale_factor}, shift_factor {vae.shift_factor}')


def load(path):
    x = np.asarray(Image.open(path).convert('RGB'), np.float32) / 127.5 - 1
    return torch.from_numpy(x).permute(2, 0, 1)[None]


def to_uint8(t):
    return ((t[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)


for res in a.res:
    root = f'dataset/UIEB_{res}/{a.split}'
    hr_dir, sr_dir = f'{root}/hr_{res}', f'{root}/sr_16_{res}'
    names = sorted(os.listdir(hr_dir))
    rec_p, rec_s, inp_p, inp_s, zs = [], [], [], [], []
    for n in names:
        hr, sr = load(f'{hr_dir}/{n}').to(dev), load(f'{sr_dir}/{n}').to(dev)
        z = vae.encode(hr)
        zs.append(z.cpu())
        rec = to_uint8(vae.decode(z))
        ref, inp = to_uint8(hr), to_uint8(sr)
        rec_p.append(calculate_psnr(rec, ref)); rec_s.append(calculate_ssim(rec, ref))
        inp_p.append(calculate_psnr(inp, ref)); inp_s.append(calculate_ssim(inp, ref))
    z = torch.cat(zs)
    print(f'\n=== {res}x{res} images -> {res // vae.downsample}x{res // vae.downsample}x{vae.latent_channels} latents '
          f'({len(names)} {a.split} images)')
    print(f'  VAE ceiling   (reference -> encode -> decode): PSNR {np.mean(rec_p):6.2f} dB | SSIM {np.mean(rec_s):.4f}'
          f'   [worst image {np.min(rec_p):.2f} dB]')
    print(f'  Do-nothing floor (underwater input vs ref)   : PSNR {np.mean(inp_p):6.2f} dB | SSIM {np.mean(inp_s):.4f}')
    print(f'  Scaled latent stats: mean {z.mean():+.3f}, std {z.std():.3f} '
          f'(ideal std ~1.0; suggested scale_factor = {vae.scale_factor / z.std().item():.5f})')
