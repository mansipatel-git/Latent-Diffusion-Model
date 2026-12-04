"""No-reference underwater quality scores used by the demo (same formulas as analysis/eval_noref.py).

UIQM  (Panetta et al., IEEE JOE 2016)  = 0.0282*UICM + 0.2953*UISM + 3.5753*UIConM
UCIQE (Yang & Sowmya, IEEE TIP 2015)   = 0.4680*sigma_chroma + 0.2745*con_L + 0.2576*mean_saturation
Higher is better for both. Input: uint8 RGB array (H, W, 3).
"""
import math

import numpy as np
from scipy import ndimage
from skimage.color import rgb2lab


def _trimmed_mean_var(x, alpha=0.1):
    x = np.sort(x.ravel())
    k = len(x)
    lo, hi = int(math.ceil(alpha * k)), int(math.floor(alpha * k))
    mu = x[lo:k - hi].mean()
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
    x = np.asarray(img_u8).astype(np.float64)
    return 0.0282 * _uicm(x) + 0.2953 * _uism(x) + 3.5753 * _uiconm(x)


def uciqe(img_u8):
    lab = rgb2lab(np.asarray(img_u8))
    L = lab[..., 0] / 100.0
    chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2) / 100.0
    flat = np.sort(L.ravel())
    k = max(1, int(round(0.01 * flat.size)))
    con_l = flat[-k:].mean() - flat[:k].mean()
    sat = chroma / np.maximum(np.sqrt(chroma ** 2 + L ** 2), 1e-6)
    return 0.4680 * chroma.std() + 0.2745 * con_l + 0.2576 * sat.mean()
