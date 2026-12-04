"""Make fixed-size copies of the (already de-duplicated) UIEB split for training.

Reads : dataset/UIEB/{sr_16_128,hr_128}/{train,test}/   (full-size images)
Writes: dataset/UIEB_<res>/{train,test}/{sr_16_<res>,hr_<res>}/

The source folder is never modified. Resizing is bicubic to a square, the same
way prepare_new_test.py did it.

Usage (from the repo root):
    python scripts/prepare_uieb_resized.py --res 128
    python scripts/prepare_uieb_resized.py --res 256
"""
import argparse
import os
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--src', default='dataset/UIEB')
p.add_argument('--res', type=int, default=128)
p.add_argument('--overwrite', action='store_true')
a = p.parse_args()

dst_root = f'dataset/UIEB_{a.res}'
for split in ['train', 'test']:
    for src_dir, dst_dir in [('sr_16_128', f'sr_16_{a.res}'), ('hr_128', f'hr_{a.res}')]:
        src = os.path.join(a.src, src_dir, split)
        dst = os.path.join(dst_root, split, dst_dir)
        os.makedirs(dst, exist_ok=True)
        names = sorted(f for f in os.listdir(src) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')))
        done = 0
        for n in names:
            out = os.path.join(dst, os.path.splitext(n)[0] + '.png')
            if os.path.exists(out) and not a.overwrite:
                continue
            Image.open(os.path.join(src, n)).convert('RGB').resize((a.res, a.res), Image.BICUBIC).save(out)
            done += 1
        print(f'{dst}: {len(os.listdir(dst))} images ({done} written now)')
