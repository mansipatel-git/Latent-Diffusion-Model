import os
import glob
import math
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

# Latest inference results folder
result_dir = "experiments_test/underwater_new_test_261107_150938/results"

if not os.path.isdir(result_dir):
    raise FileNotFoundError(f"Results folder not found: {result_dir}")

sr_files = sorted(glob.glob(os.path.join(result_dir, "*_sr.png")))

if not sr_files:
    raise FileNotFoundError("No enhanced *_sr.png images found!")

psnr_values = []
ssim_values = []

print("Results folder:", result_dir)
print("-" * 65)

for sr_path in sr_files:
    hr_path = sr_path.replace("_sr.png", "_hr.png")

    if not os.path.exists(hr_path):
        print("Missing reference:", os.path.basename(hr_path))
        continue

    sr = cv2.imread(sr_path)
    hr = cv2.imread(hr_path)

    if sr is None or hr is None:
        print("Could not read:", sr_path)
        continue

    if sr.shape != hr.shape:
        print("Dimension mismatch:", os.path.basename(sr_path))
        continue

    # PSNR
    mse = np.mean(
        (sr.astype(np.float64) - hr.astype(np.float64)) ** 2
    )

    psnr = float("inf") if mse == 0 else 10 * math.log10(
        (255.0 ** 2) / mse
    )

    # SSIM (RGB, channel-wise)
    sr_rgb = cv2.cvtColor(sr, cv2.COLOR_BGR2RGB)
    hr_rgb = cv2.cvtColor(hr, cv2.COLOR_BGR2RGB)

    ssim_value = ssim(
        sr_rgb,
        hr_rgb,
        channel_axis=2,
        data_range=255
    )

    psnr_values.append(psnr)
    ssim_values.append(ssim_value)

    print(
        f"{os.path.basename(sr_path):25s} "
        f"PSNR: {psnr:.4f} dB   SSIM: {ssim_value:.4f}"
    )

print("\n" + "=" * 65)
print("FINAL RESULTS")
print("=" * 65)
print("Images evaluated:", len(psnr_values))

if psnr_values:
    print(f"Average PSNR: {np.mean(psnr_values):.4f} dB")
    print(f"Average SSIM: {np.mean(ssim_values):.4f}")
else:
    print("No valid image pairs found!")
