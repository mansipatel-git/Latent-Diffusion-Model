import os
import glob
import cv2
import numpy as np
import pandas as pd
from core.metrics import calculate_psnr, calculate_ssim

result_dir = "experiments_test/underwater_test_261106_172627/results"

sr_files = sorted(glob.glob(os.path.join(result_dir, "*_sr.png")))

results = []

for sr_path in sr_files:
    hr_path = sr_path.replace("_sr.png", "_hr.png")

    if not os.path.exists(hr_path):
        print("Missing HR:", hr_path)
        continue

    # Read images
    sr = cv2.cvtColor(cv2.imread(sr_path), cv2.COLOR_BGR2RGB)
    hr = cv2.cvtColor(cv2.imread(hr_path), cv2.COLOR_BGR2RGB)

    if sr.shape != hr.shape:
        print("Shape mismatch:", sr_path)
        continue

    psnr = calculate_psnr(sr, hr)
    ssim = calculate_ssim(sr, hr)

    results.append({
        "Image": os.path.basename(sr_path),
        "PSNR": psnr,
        "SSIM": ssim
    })

df = pd.DataFrame(results)

print("\nIndividual Image Metrics:")
print(df.to_string(index=False))

print("\n========== FINAL RESULTS ==========")
print("Total Images:", len(df))
print("Average PSNR:", df["PSNR"].mean())
print("Average SSIM:", df["SSIM"].mean())

df.to_csv("PSNR_SSIM_results.csv", index=False)

print("\nResults saved to PSNR_SSIM_results.csv")
