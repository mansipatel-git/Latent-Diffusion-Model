"""BTP demo v2: underwater image enhancement with all four trained models.

Pages
    /           home page (results table + links)
    /baseline   1. Baseline DM              (pixel model, normal weights, paper's 10-step sampler)
    /best       2. Baseline + EMA + DPM++   (pixel model, EMA weights, DPM-Solver++ 5 steps)
    /ldm        3. VAE-LDM                  (latent model, EMA weights, DPM-Solver++ 5 steps)
    /wavelet    4. Wavelet                  (Haar wavelet model, EMA weights, DPM-Solver++ 5 steps)
    /compare    upload a raw photo (+ optional reference) -> all four outputs side by side with
                PSNR, SSIM (needs the reference), UIQM and UCIQE (raw and enhanced)

Run (from the repo root, inside tmux):
    python demo/app.py --gpu 0            # private:  http://localhost:7860
    python demo/app.py --gpu 0 --share    # also prints a public https://....gradio.live link (72 h)
    python demo/app.py --gpu ""           # CPU only (slower)
    python demo/app.py --gpu "" --host 0.0.0.0 --port 7860   # cloud server / Docker / HF Space

This file only READS the trained checkpoints. Nothing in the project is modified.
"""
import argparse
import json
import os
import sys
import threading
import time

p = argparse.ArgumentParser()
p.add_argument('--gpu', default='0', help="GPU id, or '' for CPU")
p.add_argument('--port', type=int, default=7860)
p.add_argument('--share', action='store_true', help='also create a public gradio.live link')
p.add_argument('--host', default='127.0.0.1', help="use 0.0.0.0 on a cloud server / Docker / HF Space")
p.add_argument('--offline', action='store_true', help='do not contact Hugging Face (VAE must already be cached)')
a = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu          # before torch is imported
if a.offline:
    os.environ.setdefault('HF_HUB_OFFLINE', '1')    # VAE is already in the local cache
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

import warnings  # noqa: E402
import logging  # noqa: E402
warnings.filterwarnings('ignore')
logging.getLogger('base').setLevel(logging.ERROR)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import gradio as gr  # noqa: E402
from PIL import Image  # noqa: E402

import model.networks as networks  # noqa: E402
from core.logger import dict_to_nonedict  # noqa: E402
from core.metrics import calculate_psnr, calculate_ssim  # noqa: E402
from model.dpm_solver import enhance, initial_noise  # noqa: E402
from noref import uciqe, uiqm  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
SIZE = 128  # the models were trained at 128x128
LOCK = threading.Lock()


# ------------------------------------------------------------------ load the trained models (read-only)
def load(cfg_path, use_ema):
    c = json.load(open(cfg_path))
    c['distributed'], c['gpu_ids'] = False, None
    opt = dict_to_nonedict(c)
    ckpt = opt['path']['resume_state']
    net = networks.define_G(opt)
    net.set_new_noise_schedule(opt['model']['beta_schedule']['val'], 'cpu')
    missing, unexpected = net.load_state_dict(torch.load(f'{ckpt}_gen.pth', map_location='cpu'), strict=False)
    bad = [k for k in list(missing) + list(unexpected) if not k.startswith('style_loss.')]
    if bad:
        raise RuntimeError(f'{ckpt}_gen.pth does not match the model: {bad[:5]}')
    if use_ema:
        net.denoise_fn.load_state_dict(torch.load(f'{ckpt}_ema.pth', map_location='cpu'), strict=True)
    net.set_new_noise_schedule(opt['model']['beta_schedule']['val'], DEV)
    return net.to(DEV).eval(), ckpt


print(f'Loading models on {DEV.upper()} ...')
pix_plain, PIX_CKPT = load('config/pixel_test_128.json', use_ema=False)
pix_ema, _ = load('config/pixel_test_128.json', use_ema=True)
ldm_ema, LDM_CKPT = load('config/ldm_test_128.json', use_ema=True)
wav_ema, WAV_CKPT = load('config/wavelet_test_128.json', use_ema=True)

ORDER = ['baseline', 'best', 'ldm', 'wavelet']
MODELS = {
    'baseline': dict(title='1. Baseline DM', net=pix_plain, sampler='ddim_paper', steps=10,
                     desc='The original pixel diffusion model with normal weights and the paper’s 10 searched steps.'),
    'best': dict(title='2. Baseline + EMA + DPM-Solver++', net=pix_ema, sampler='dpm++', steps=5,
                 desc='The same pixel model with EMA weights and the DPM-Solver++ sampler: 5 steps instead of 10.'),
    'ldm': dict(title='3. VAE-LDM + EMA + DPM-Solver++', net=ldm_ema, sampler='dpm++', steps=5,
                desc='Latent diffusion: a frozen VAE compresses the photo to 16×16×16, the UNet denoises the latent, '
                     'and the VAE decoder rebuilds the image.'),
    'wavelet': dict(title='4. Wavelet + EMA + DPM-Solver++', net=wav_ema, sampler='dpm++', steps=5,
                    desc='Wavelet diffusion: a lossless Haar wavelet splits the photo into 4 bands (64×64×12), the UNet '
                         'denoises the bands, and the inverse wavelet rebuilds the image exactly.'),
}


# ------------------------------------------------------------------ inference
def prep(img):
    return img.convert('RGB').resize((SIZE, SIZE), Image.BICUBIC)


def to_tensor(img):
    x = np.asarray(prep(img), np.float32) / 127.5 - 1
    return torch.from_numpy(x).permute(2, 0, 1)[None]


def to_image(t):
    return Image.fromarray(((t[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8))


@torch.no_grad()
def run(key, img):
    m = MODELS[key]
    x = to_tensor(img).to(DEV)
    net = m['net']
    shape = tuple((net.encode(x) if hasattr(net, 'vae') else x).shape)
    with LOCK:
        if DEV == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        y = enhance(net, x, m['sampler'], m['steps'], noise=initial_noise(shape, DEV))[0]
        if DEV == 'cuda':
            torch.cuda.synchronize()
        ms = 1000 * (time.perf_counter() - t0)
    return to_image(y), ms


def ref_scores(out, ref):
    r = np.asarray(prep(ref))
    o = np.asarray(out)
    return calculate_psnr(o, r), calculate_ssim(o, r)


print('Warming up ...')
_dummy = Image.new('RGB', (SIZE, SIZE), (40, 90, 120))
for _k in ORDER:
    run(_k, _dummy)
print('Ready.')


# ------------------------------------------------------------------ pages
FOOT = (f'Models run on **{DEV.upper()}** at {SIZE}×{SIZE} (the size they were trained at). '
        'Uploaded photos are resized to 128×128. Checkpoints are only read, never changed.')
METRIC_NOTE = ('**PSNR / SSIM** compare the output with the reference (higher = closer). '
               '**UIQM / UCIQE** are no-reference underwater quality scores (higher = more colour, sharpness and '
               'contrast); they need no reference but can also reward strong, wrong colours.')


def model_page(key):
    m = MODELS[key]
    gr.Markdown(f'# {m["title"]}\n{m["desc"]}')
    with gr.Row():
        inp = gr.Image(type='pil', label='Raw underwater photo', height=380, sources=['upload', 'clipboard'])
        ref = gr.Image(type='pil', label='Reference (optional)', height=380, sources=['upload', 'clipboard'])
        out = gr.Image(type='pil', label=f'Enhanced ({SIZE}×{SIZE})', height=380, format='png', interactive=False)
    btn = gr.Button('Enhance', variant='primary')
    info = gr.Markdown()

    def fn(img, reference):
        if img is None:
            return None, '⚠️ Please upload a photo first.'
        y, ms = run(key, img)
        raw = prep(img)
        rows = ['| | Time | PSNR ↑ | SSIM ↑ | UIQM ↑ | UCIQE ↑ |', '|---|---|---|---|---|---|',
                f'| Raw input | – | – | – | {uiqm(raw):.3f} | {uciqe(raw):.4f} |']
        if reference is not None:
            ps, ss = ref_scores(y, reference)
            rows.append(f'| **Enhanced** | {ms:.0f} ms | {ps:.2f} dB | {ss:.4f} | {uiqm(y):.3f} | {uciqe(y):.4f} |')
        else:
            rows.append(f'| **Enhanced** | {ms:.0f} ms | – | – | {uiqm(y):.3f} | {uciqe(y):.4f} |')
        return y, '\n'.join(rows) + f'\n\n{m["steps"]} sampling steps on {DEV.upper()}.'

    btn.click(fn, [inp, ref], [out, info], api_name=f'enhance_{key}')
    gr.Markdown(METRIC_NOTE + '\n\n' + FOOT)


def compare_page():
    gr.Markdown('# Compare all four models\nUpload one raw underwater photo. Optionally add its clean reference '
                '(for example a UIEB test pair) to also get PSNR and SSIM.')
    with gr.Row():
        inp = gr.Image(type='pil', label='Raw underwater photo', height=280, sources=['upload', 'clipboard'])
        ref = gr.Image(type='pil', label='Reference (optional)', height=280, sources=['upload', 'clipboard'])
    btn = gr.Button('Enhance with all four', variant='primary')
    with gr.Row():
        o0 = gr.Image(type='pil', label='Raw input (128×128)', height=250, format='png', interactive=False)
        outs = [gr.Image(type='pil', label=MODELS[k]['title'], height=250, format='png', interactive=False)
                for k in ORDER]
    table = gr.Markdown()

    def fn(img, reference):
        if img is None:
            return [None] * 5 + ['⚠️ Please upload a photo first.']
        raw = prep(img)
        u_raw = uiqm(raw)
        rows = ['| Model | Steps | Time | PSNR ↑ | SSIM ↑ | UIQM ↑ | UCIQE ↑ |',
                '|---|---|---|---|---|---|---|',
                f'| Raw input | – | – | – | – | {u_raw:.3f} | {uciqe(raw):.4f} |']
        images, best = [], {}
        for k in ORDER:
            y, ms = run(k, img)
            images.append(y)
            u, c = uiqm(y), uciqe(y)
            if reference is not None:
                ps, ss = ref_scores(y, reference)
                best.setdefault('psnr', (k, ps))
                if ps > best['psnr'][1]:
                    best['psnr'] = (k, ps)
                psnr_txt, ssim_txt = f'{ps:.2f} dB', f'{ss:.4f}'
            else:
                psnr_txt = ssim_txt = '–'
            best.setdefault('uiqm', (k, u))
            if u > best['uiqm'][1]:
                best['uiqm'] = (k, u)
            rows.append(f'| {MODELS[k]["title"]} | {MODELS[k]["steps"]} | {ms:.0f} ms | {psnr_txt} | {ssim_txt} | '
                        f'{u:.3f} ({u - u_raw:+.2f}) | {c:.4f} |')
        if reference is not None:
            r = prep(reference)
            rows.append(f'| Reference | – | – | – | – | {uiqm(r):.3f} | {uciqe(r):.4f} |')
        summary = [f'**Highest UIQM:** {MODELS[best["uiqm"][0]]["title"]}']
        if reference is not None:
            summary.insert(0, f'**Highest PSNR:** {MODELS[best["psnr"][0]]["title"]} ({best["psnr"][1]:.2f} dB)')
        else:
            summary.append('Add a reference image to also see PSNR and SSIM.')
        text = '\n'.join(rows) + '\n\nUIQM change vs raw in brackets.\n\n' + ' · '.join(summary)
        return [raw] + images + [text]

    btn.click(fn, [inp, ref], [o0] + outs + [table], api_name='compare')
    gr.Markdown(METRIC_NOTE + '\n\n' + FOOT)


with gr.Blocks(title='Underwater Image Enhancement · BTP Demo') as demo:
    gr.Markdown('# Underwater Image Enhancement · BTP Demo\n'
                'Choose a model, or compare all four on the same photo.')
    with gr.Row():
        for _k in ORDER:
            gr.Button(MODELS[_k]['title'], link=f'/{_k}', variant='primary' if _k == 'best' else 'secondary')
    gr.Button('Compare all four (PSNR · SSIM · UIQM)', link='/compare', variant='primary')
    gr.Markdown(
        '| Model | PSNR (test-90) | SSIM (test-90) | UIQM (C60) | Time / image | Training |\n'
        '|---|---|---|---|---|---|\n'
        '| Raw input | – | – | 2.292 | – | – |\n'
        '| 1. Baseline DM | 24.62 dB | 0.9269 | 3.010 | ~78 ms | ~22 h |\n'
        '| 2. Baseline + EMA + DPM-Solver++ | **24.90 dB** | **0.9273** | 3.028 | **~40 ms** | ~22 h |\n'
        '| 3. VAE-LDM + EMA + DPM-Solver++ | 19.80 dB | 0.7419 | 3.026 | ~48 ms | ~9.5 h |\n'
        '| 4. Wavelet + EMA + DPM-Solver++ | 23.77 dB | 0.9252 | **3.052** | ~41 ms | ~9.5 h |\n\n'
        'PSNR/SSIM on the 90 UIEB test images, UIQM on the Challenging-60 images, at 128×128.')
    gr.Markdown(FOOT)

for _key in ORDER:
    with demo.route(MODELS[_key]['title'], f'/{_key}'):
        model_page(_key)
with demo.route('Compare all', '/compare'):
    compare_page()

if __name__ == '__main__':
    print(f'Pixel checkpoint:   {PIX_CKPT}\nLDM checkpoint:     {LDM_CKPT}\nWavelet checkpoint: {WAV_CKPT}')
    demo.queue(default_concurrency_limit=1).launch(server_name=a.host, server_port=a.port, share=a.share)
