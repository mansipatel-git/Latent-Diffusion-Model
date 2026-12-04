"""Haar wavelet transform used as a lossless "encoder / decoder" for diffusion.

encode: image (B,3,H,W) in [-1,1]  ->  bands (B,12,H/2,W/2): [LL(3), LH(3), HL(3), HH(3)]
decode: bands -> image, EXACTLY (up to float rounding): no information is lost.

For every 2x2 pixel block [[a, b], [c, d]]:
    LL = (a + b + c + d) / 4   average     -> colour / low frequencies
    LH = (a + b - c - d) / 4   top-bottom  -> horizontal edges
    HL = (a - b + c - d) / 4   left-right  -> vertical edges
    HH = (a - b - c + d) / 4   diagonal    -> fine detail
Dividing by 4 keeps every band in [-1, 1], the same range as the pixel images the
noise schedule was designed for, so no extra scale factor is needed.

It has the same interface as model.latent.FrozenVAE, so LatentGaussianDiffusion,
the DPM-Solver++ sampler, the test scripts and the demo work with it unchanged.
It has no weights and needs no training.
"""
import torch


class HaarTransform:
    def __init__(self):
        self.downsample = 2        # 128x128 -> 64x64
        self.latent_channels = 12  # 4 bands x RGB
        self.scale_factor = 1.0
        self.shift_factor = 0.0

    @torch.no_grad()
    def encode(self, x):
        a, b = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
        c, d = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
        ll = (a + b + c + d) / 4
        lh = (a + b - c - d) / 4
        hl = (a - b + c - d) / 4
        hh = (a - b - c + d) / 4
        return torch.cat([ll, lh, hl, hh], dim=1).float()

    @torch.no_grad()
    def decode(self, z):
        ll, lh, hl, hh = torch.chunk(z, 4, dim=1)
        B, C, h, w = ll.shape
        x = torch.empty(B, C, 2 * h, 2 * w, device=z.device, dtype=z.dtype)
        x[:, :, 0::2, 0::2] = ll + lh + hl + hh
        x[:, :, 0::2, 1::2] = ll + lh - hl - hh
        x[:, :, 1::2, 0::2] = ll - lh + hl - hh
        x[:, :, 1::2, 1::2] = ll - lh - hl + hh
        return x.clamp(-1, 1)
