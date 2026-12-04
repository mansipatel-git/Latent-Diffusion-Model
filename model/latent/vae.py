"""Frozen pretrained VAE used to move images in and out of latent space.

The VAE is NOT trained. It is deliberately kept out of the diffusion model's
nn.Module tree, so it is not saved in checkpoints, not counted in the
parameter count and not handed to the optimizer.
"""
import torch


class FrozenVAE:
    def __init__(self, pretrained='stabilityai/sd-vae-ft-mse', subfolder=None, scale_factor=None,
                 shift_factor=None, use_mean=True, dtype='float32'):
        from diffusers import AutoencoderKL  # imported lazily: only LDM configs need diffusers

        self.dtype = getattr(torch, dtype)
        self.vae = AutoencoderKL.from_pretrained(pretrained, subfolder=subfolder, torch_dtype=self.dtype)
        self.vae.eval().requires_grad_(False)
        # normalise latents to roughly zero mean / unit variance:  z = (z_raw - shift) * scale
        # SD VAE: scale 0.18215, no shift.  FLUX VAE: scale 0.3611, shift 0.1159.
        cfg = self.vae.config
        self.scale_factor = float(scale_factor) if scale_factor else float(cfg.scaling_factor)
        if shift_factor is not None:
            self.shift_factor = float(shift_factor)
        else:
            self.shift_factor = float(getattr(cfg, 'shift_factor', None) or 0.0)
        self.use_mean = use_mean  # mean of q(z|x) -> deterministic latents (standard for restoration)
        self.downsample = 2 ** (len(self.vae.config.block_out_channels) - 1)  # 8 for SD VAE
        self.latent_channels = self.vae.config.latent_channels             # 4 for SD VAE

    def _to(self, device):
        if next(self.vae.parameters()).device != device:
            self.vae.to(device)

    @torch.no_grad()
    def encode(self, x):
        """x: (B,3,H,W) in [-1,1]  ->  z: (B,4,H/8,W/8), scaled."""
        self._to(x.device)
        dist = self.vae.encode(x.to(self.dtype)).latent_dist
        z = dist.mean if self.use_mean else dist.sample()
        return ((z - self.shift_factor) * self.scale_factor).float()

    @torch.no_grad()
    def decode(self, z, chunk=16):
        """z: (B,4,h,w), scaled  ->  x: (B,3,8h,8w) in [-1,1]."""
        self._to(z.device)
        outs = [self.vae.decode((zc / self.scale_factor + self.shift_factor).to(self.dtype)).sample
                for zc in z.split(chunk)]
        return torch.cat(outs).float().clamp(-1, 1)
