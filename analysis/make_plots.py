"""Make report/slide charts from the saved test results (no GPU, no model needed).

Reads   experiments_sampler/*/summary.csv  and  experiments_test/*noema*/psnr_ssim.csv
Writes  analysis/plots/*.png

Usage (from the repo root):  python analysis/make_plots.py
"""
import csv
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
OUT = 'analysis/plots'
os.makedirs(OUT, exist_ok=True)

NAVY, RED, BLUE, GREY = '#12284A', '#E5484D', '#2E7FD9', '#9DB4C8'
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 150})


def summary(name):
    """Latest complete summary.csv for a run name (most rows wins, then newest)."""
    best = None
    for f in sorted(glob.glob(f'experiments_sampler/{name}_samplers_*/summary.csv')):
        rows = list(csv.DictReader(open(f)))
        if best is None or len(rows) >= len(best[1]):
            best = (f, rows)
    if best is None:
        return None
    print(f'  using {best[0]}')
    return [dict(sampler=r['sampler'], steps=int(r['steps']), psnr=float(r['psnr']),
                 ssim=float(r['ssim']), ms=float(r['ms_per_image'])) for r in best[1]]


def pick(rows, sampler, steps=None):
    for r in rows:
        if r['sampler'] == sampler and (steps is None or r['steps'] == steps):
            return r


def avg_csv(pattern):
    f = sorted(glob.glob(pattern))[-1]
    rows = list(csv.DictReader(open(f)))
    return sum(float(r['psnr']) for r in rows) / len(rows), sum(float(r['ssim']) for r in rows) / len(rows)


print('Reading results ...')
pix128, ldm128 = summary('pixel_underwater_128_test'), summary('ldm_underwater_128_test')
pix256, ldm256 = summary('pixel_underwater_256_test'), summary('ldm_underwater_256_test')
base_psnr, base_ssim = avg_csv('experiments_test/pixel_underwater_128_test_noema_*/psnr_ssim.csv')
base_ms = pick(pix128, 'DDIM-paper')['ms']  # same network and sampler; EMA does not change speed


# ------------------------------------------------------------ 1. quality vs steps
def steps_panel(ax, rows, title, ylim):
    for sampler, colour in [('DDIM', RED), ('DPM-Solver++', BLUE)]:
        pts = sorted((r['steps'], r['psnr']) for r in rows if r['sampler'] == sampler)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', color=colour, lw=2.5, ms=7, label=sampler)
    paper = pick(rows, 'DDIM-paper')
    ax.plot(paper['steps'], paper['psnr'], '*', color=NAVY, ms=18, label='Paper’s 10 searched steps')
    ddpm = pick(rows, 'DDPM')
    if ddpm:
        ax.plot(ddpm['steps'], ddpm['psnr'], 's', color=GREY, ms=9, label='DDPM (2000 steps)')
    ax.set(xscale='log', xlabel='Sampling steps (log scale)', ylabel='PSNR (dB), 0.5 dB window', title=title,
           ylim=ylim)
    ax.legend(fontsize=10, loc='lower right')


# same 0.5 dB window on both panels, so the visible differences are honest
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
steps_panel(ax[0], pix128, 'Pixel model (DM + EMA), 128×128', (24.55, 25.05))
steps_panel(ax[1], ldm128, 'Latent model (LDM + EMA), 128×128', (19.55, 20.05))
fig.suptitle('Image quality vs number of sampling steps (90 UIEB test images)', fontweight='bold')
fig.tight_layout(); fig.savefig(f'{OUT}/1_quality_vs_steps.png'); plt.close(fig)

# ------------------------------------------------------------ 2. speed vs steps
fig, ax = plt.subplots(figsize=(7.5, 4.8))
for rows, label, colour, mk in [(pix128, 'Pixel DM', BLUE, 'o'), (ldm128, 'LDM', RED, 's')]:
    pts = sorted((r['steps'], r['ms']) for r in rows if r['sampler'] == 'DPM-Solver++')
    ax.plot([p[0] for p in pts], [p[1] for p in pts], mk + '-', color=colour, lw=2.5, ms=7,
            label=f'{label} + DPM-Solver++')
    paper = pick(rows, 'DDIM-paper')
    ax.plot(paper['steps'], paper['ms'], '*', color=colour, ms=16, mec=NAVY, label=f'{label}, paper’s sampler')
ax.set(xscale='log', xlabel='Sampling steps (log scale)', ylabel='Time per image (ms)',
       title='Speed vs number of steps (one image at a time, L40S GPU)')
ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig(f'{OUT}/2_speed_vs_steps.png'); plt.close(fig)

# ------------------------------------------------------------ 3. final model comparison
best = pick(pix128, 'DPM-Solver++', 5)
ldm = pick(ldm128, 'DDIM-paper')
names = ['Baseline DM\n(paper sampler)', 'DM + EMA +\nDPM-Solver++ (5)', 'LDM + EMA\n(paper sampler)']
vals = {'PSNR (dB) ↑': [base_psnr, best['psnr'], ldm['psnr']],
        'SSIM ↑': [base_ssim, best['ssim'], ldm['ssim']],
        'Time per image (ms) ↓': [base_ms, best['ms'], ldm['ms']]}
fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
for ax, (metric, v) in zip(axes, vals.items()):
    bars = ax.bar(names, v, color=[GREY, BLUE, RED], edgecolor=NAVY)
    ax.set_title(metric, fontweight='bold')
    for b, x in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{x:.2f}' if x > 1 else f'{x:.4f}',
                ha='center', va='bottom', fontsize=11)
    ax.tick_params(axis='x', labelsize=10)
    if 'PSNR' in metric:
        ax.set_ylim(15, max(v) + 2)
    if 'SSIM' in metric:
        ax.set_ylim(0.6, 1.0)
fig.suptitle('Final comparison of the three models (128×128, 90 UIEB test images)', fontweight='bold')
fig.tight_layout(); fig.savefig(f'{OUT}/3_model_comparison.png'); plt.close(fig)

# ------------------------------------------------------------ 4. 128 vs 256
if pix256 and ldm256:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    groups = ['Pixel DM + EMA', 'LDM + EMA']
    v128 = [pick(pix128, 'DPM-Solver++', 5)['psnr'], pick(ldm128, 'DPM-Solver++', 5)['psnr']]
    v256 = [pick(pix256, 'DPM-Solver++', 5)['psnr'], pick(ldm256, 'DPM-Solver++', 5)['psnr']]
    x = range(len(groups))
    b1 = ax.bar([i - 0.2 for i in x], v128, 0.4, color=BLUE, edgecolor=NAVY, label='Tested at 128×128')
    b2 = ax.bar([i + 0.2 for i in x], v256, 0.4, color=GREY, edgecolor=NAVY, label='Tested at 256×256')
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{b.get_height():.2f}', ha='center', va='bottom')
    ax.set_xticks(list(x)); ax.set_xticklabels(groups)
    ax.set(ylabel='PSNR (dB)', ylim=(15, 27), title='Test resolution: 128 vs 256 (DPM-Solver++, 5 steps)')
    ax.legend()
    fig.tight_layout(); fig.savefig(f'{OUT}/4_128_vs_256.png'); plt.close(fig)

# ------------------------------------------------------------ 5. quality-speed trade-off
fig, ax = plt.subplots(figsize=(7.5, 4.8))
for sampler, colour, mk in [('DDIM', RED, 'o'), ('DPM-Solver++', BLUE, 'o'), ('DDIM-paper', NAVY, '*')]:
    rs = [r for r in pix128 if r['sampler'] == sampler]
    ax.scatter([r['ms'] for r in rs], [r['psnr'] for r in rs], color=colour, s=160 if mk == '*' else 60,
               marker=mk, label='Paper’s sampler' if sampler == 'DDIM-paper' else sampler, zorder=3)
    for r in rs:
        ax.annotate(f'{r["steps"]}', (r['ms'], r['psnr']), textcoords='offset points', xytext=(6, 4), fontsize=9)
ax.set(xscale='log', xlabel='Time per image (ms, log scale) — left is faster',
       ylabel='PSNR (dB) — up is better', title='Quality vs speed, pixel model (numbers = steps)')
ax.legend(fontsize=10)
fig.tight_layout(); fig.savefig(f'{OUT}/5_quality_vs_speed.png'); plt.close(fig)

print('\nSaved:')
for f in sorted(os.listdir(OUT)):
    print('  ', os.path.join(OUT, f))
