"""Training-free samplers for the trained underwater diffusion model.

All samplers reuse the SAME trained network (it predicts the noise eps) and the
SAME 2000-step linear noise schedule. Only the reverse-time update rule differs:

  ddpm        ancestral DDPM, all 2000 steps, stochastic (quality reference)
  ddim_paper  deterministic DDIM on the paper's searched 10 timesteps
              (identical to the repo's default sampler)
  ddim        deterministic DDIM on N evenly spaced timesteps
  dpm++       DPM-Solver++ multistep (order 1 or 2) on N timesteps
              (Lu et al., 2022, "DPM-Solver++: Fast Solver for Guided Sampling
              of Diffusion Probabilistic Models")

Notation (VP diffusion):  x_t = alpha_t * x0 + sigma_t * eps
  alpha_t = sqrt(alphas_cumprod[t]),  sigma_t = sqrt(1 - alphas_cumprod[t]),
  lambda_t = log(alpha_t / sigma_t)   (half log-SNR)

DPM-Solver++ works with the data prediction x0 = (x_t - sigma_t * eps) / alpha_t.
First-order DPM-Solver++ is exactly DDIM; the 2nd-order multistep version adds a
correction from the previous step's x0 prediction at no extra network cost.
Every sampler uses one network evaluation (NFE) per timestep; the last step
jumps straight to clean data (alpha=1, sigma=0), like the repo's DDIM.
"""
import math

import numpy as np
import torch

PAPER_STEPS = [1898, 1640, 1539, 1491, 1370, 1136, 972, 858, 680, 340]  # repo default (searched)
SAMPLERS = ('ddpm', 'ddim_paper', 'ddim', 'dpm++')
SEED = 44444  # same seed as the repo's default sampler


# ---------------------------------------------------------------- schedule helpers
def _coeffs(alphas_cumprod, t):
    ac = float(alphas_cumprod[int(t)])
    a, s = math.sqrt(ac), math.sqrt(1.0 - ac)
    return a, s, math.log(a / s)


def get_timesteps(alphas_cumprod, steps, skip_type='time_uniform'):
    """N decreasing integer timesteps in [0, T-1]; one network call each."""
    ac = np.asarray(alphas_cumprod.detach().cpu().double() if torch.is_tensor(alphas_cumprod) else alphas_cumprod)
    T = len(ac)
    if skip_type == 'time_uniform':          # evenly spaced in t: 1999, 1799, ..., 200 for N=10
        ts = np.linspace(T - 1, 0, steps + 1)[:-1]
    elif skip_type == 'time_quadratic':      # denser near low noise
        ts = np.linspace(math.sqrt(T - 1), 0, steps + 1)[:-1] ** 2
    elif skip_type == 'logSNR':              # evenly spaced in lambda (recommended for low-res pixel DPMs)
        lam = 0.5 * np.log(ac / (1 - ac))   # decreasing in t
        grid = np.linspace(lam[-1], lam[0], steps + 1)[:-1]
        ts = np.array([np.abs(lam - g).argmin() for g in grid], dtype=np.float64)
    else:
        raise ValueError(f'unknown skip_type {skip_type!r}')
    ts = np.unique(np.round(ts).astype(int))[::-1]   # integer, strictly decreasing
    return [int(t) for t in ts]


# ---------------------------------------------------------------- core loops
def _eps(denoise_fn, cond, x, t):
    tt = torch.full((x.shape[0],), int(t), device=x.device, dtype=torch.long)
    return denoise_fn(torch.cat([cond, x], dim=1), tt)


@torch.no_grad()
def solver_loop(denoise_fn, alphas_cumprod, cond, noise, timesteps, order=2, record=False):
    """DPM-Solver++ multistep (order 1 == DDIM). Returns final x0 and optional trajectory."""
    assert order in (1, 2), 'order must be 1 or 2'
    alphas_cumprod = alphas_cumprod.detach().double().cpu()  # read once, not per step
    x, traj = noise, []
    x0_prev = lam_prev = None
    n = len(timesteps)
    for i, t in enumerate(timesteps):
        a_t, s_t, l_t = _coeffs(alphas_cumprod, t)
        x0 = (x - s_t * _eps(denoise_fn, cond, x, t)) / a_t
        if i == n - 1:
            x = x0                                    # final jump to clean data (sigma = 0)
        else:
            a_n, s_n, l_n = _coeffs(alphas_cumprod, timesteps[i + 1])
            h = l_n - l_t
            phi = math.expm1(-h)                      # e^{-h} - 1  (negative)
            x = (s_n / s_t) * x - a_n * phi * x0      # 1st order (== DDIM)
            if order == 2 and x0_prev is not None:    # 2nd-order multistep correction
                r = (l_t - lam_prev) / h
                x = x - 0.5 * a_n * phi * (x0 - x0_prev) / r
        x0_prev, lam_prev = x0, l_t
        if record:
            traj.append(x)
    return x, traj


@torch.no_grad()
def ddpm_loop(netG, cond, noise, clip_x0=True, record_every=200, generator=None):
    """Ancestral DDPM over all T steps (stochastic; uses `generator` for reproducibility)."""
    ac = netG.alphas_cumprod.detach().double().cpu()
    c1, c2 = netG.posterior_mean_coef1, netG.posterior_mean_coef2
    logvar = netG.posterior_log_variance_clipped
    x, traj = noise, []
    for t in range(len(ac) - 1, -1, -1):
        a_t, s_t, _ = _coeffs(ac, t)
        x0 = (x - s_t * _eps(netG.denoise_fn, cond, x, t)) / a_t
        if clip_x0:
            x0 = x0.clamp(-1, 1)
        mean = c1[t] * x0 + c2[t] * x
        if t > 0:
            z = torch.randn(x.shape, device=x.device, generator=generator)
            x = mean + torch.exp(0.5 * logvar[t]) * z
        else:
            x = mean
        if record_every and t % record_every == 0:
            traj.append(x)
    return x, traj


# ---------------------------------------------------------------- public API
def initial_noise(shape, device, seed=SEED):
    """Same starting noise as the repo's default sampler (per image, seed 44444)."""
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, device=device, generator=g)


def resolve(sampler, steps=None, skip_type='time_uniform', order=2, alphas_cumprod=None):
    """-> (timesteps or None for ddpm, order, NFE)"""
    if sampler == 'ddpm':
        T = len(alphas_cumprod)
        return None, None, T
    if sampler == 'ddim_paper':
        return list(PAPER_STEPS), 1, len(PAPER_STEPS)
    ts = get_timesteps(alphas_cumprod, steps, skip_type)
    return ts, (1 if sampler == 'ddim' else order), len(ts)


@torch.no_grad()
def enhance(netG, x_cond_img, sampler='dpm++', steps=10, order=2, skip_type='time_uniform',
            noise=None, record=False, ddpm_seed=SEED):
    """Enhance a batch of underwater images (B,3,H,W) in [-1,1] -> (B,3,H,W) in [-1,1].

    Works for the pixel model (GaussianDiffusion) and the latent model
    (LatentGaussianDiffusion: encode -> sample latents -> decode).
    Returns (images, trajectory_list_of_images).
    """
    if sampler not in SAMPLERS:
        raise ValueError(f'sampler must be one of {SAMPLERS}, got {sampler!r}')
    latent = hasattr(netG, 'vae')
    cond = netG.encode(x_cond_img) if latent else x_cond_img
    if noise is None:
        noise = initial_noise(cond.shape, cond.device)
    ts, order_, _ = resolve(sampler, steps, skip_type, order, netG.alphas_cumprod)
    if sampler == 'ddpm':
        g = torch.Generator(device=cond.device).manual_seed(ddpm_seed)
        x, traj = ddpm_loop(netG, cond, noise, clip_x0=not latent,
                            record_every=200 if record else 0, generator=g)
    else:
        x, traj = solver_loop(netG.denoise_fn, netG.alphas_cumprod, cond, noise, ts, order_, record)
    if latent:
        x = netG.decode(x)
        traj = [netG.decode(z) for z in traj]
    else:
        x = x.clamp(-1, 1)
        traj = [z.clamp(-1, 1) for z in traj]
    return x, traj


@torch.no_grad()
def super_resolution(netG, data, continous=False, sampler='dpm++', steps=10, order=2,
                     skip_type='time_uniform'):
    """Drop-in replacement for netG.super_resolution(...) used by model.DDPM.test().

    Output format matches the repo: continous=True -> (k,3,H,W) [input, ..., final],
    continous=False -> final image (3,H,W) for batch size 1.
    """
    x, traj = enhance(netG, data['SR'], sampler, steps, order, skip_type, record=continous)
    if not continous:
        return x[-1] if x.shape[0] == 1 else x
    keep = traj[:-1]
    if len(keep) > 8:   # keep the saved process grid small
        idx = np.linspace(0, len(keep) - 1, 8).round().astype(int)
        keep = [keep[i] for i in idx]
    return torch.cat([data['SR']] + keep + [x], dim=0)
