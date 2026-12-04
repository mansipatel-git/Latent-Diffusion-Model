"""Latent-space version of the underwater diffusion model (LDM).

Pixel model:   [underwater RGB, noisy clean RGB] (6ch, HxW)  -> UNet -> noise (3ch)
Latent model:  [E(underwater),  noisy E(clean)]  (8ch, H/8)  -> UNet -> noise (4ch)
               final latent -> VAE decoder -> enhanced RGB

Everything else (noise schedule, training loss, DDIM sampler with the paper's
non-uniform skip steps) is inherited unchanged from GaussianDiffusion, so the
two models differ ONLY in where diffusion happens.
"""
import torch
from model.ddpm_trans_modules.diffusion import GaussianDiffusion


class LatentGaussianDiffusion(GaussianDiffusion):
    def __init__(self, denoise_fn, vae, **kwargs):
        super().__init__(denoise_fn, **kwargs)
        self.vae = vae  # plain object, not an nn.Module -> excluded from state_dict/optimizer

    # ---------- helpers ----------
    def encode(self, x):
        return self.vae.encode(x)

    def decode(self, z):
        return self.vae.decode(z)

    def _latent_batch(self, x_in, with_hr=True):
        z_sr = self.encode(x_in['SR'])
        out = {'SR': z_sr, 'style': z_sr}  # 'style' is unused by the sampler but must exist
        if with_hr:
            out['HR'] = self.encode(x_in['HR'])
        return out

    # ---------- training ----------
    def p_losses(self, x_in, noise=None):
        # VAE is frozen: encoding happens under no_grad inside FrozenVAE
        return super().p_losses(self._latent_batch(x_in, with_hr=True), noise=noise)

    # ---------- inference ----------
    @torch.no_grad()
    def super_resolution(self, x_in, continous=False, cand=None):
        z_in = self._latent_batch(x_in, with_hr=False)
        # parent returns [condition, intermediates..., final] when continous=True
        z_seq = self.p_sample_loop(z_in, continous=True, cand=cand)
        if continous:
            return self.decode(z_seq)        # (k,3,H,W): decoded condition + sampling trajectory
        return self.decode(z_seq[-1:])[0]    # (3,H,W): final enhanced image, same as pixel model
