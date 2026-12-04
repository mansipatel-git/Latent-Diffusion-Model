from PIL import Image
import os

base = "dataset/NEW_TEST/test"

input_dir = os.path.join(base, "testA")
reference_dir = os.path.join(base, "testB")

sr_dir = "dataset/NEW_TEST/sr_16_128/test"
hr_dir = "dataset/NEW_TEST/hr_128/test"

os.makedirs(sr_dir, exist_ok=True)
os.makedirs(hr_dir, exist_ok=True)

extensions = (".png", ".jpg", ".jpeg")

files = sorted(
    f for f in os.listdir(input_dir)
    if f.lower().endswith(extensions)
)

for filename in files:
    input_path = os.path.join(input_dir, filename)
    reference_path = os.path.join(reference_dir, filename)

    if not os.path.exists(reference_path):
        print("Missing reference:", filename)
        continue

    img_input = Image.open(input_path).convert("RGB")
    img_reference = Image.open(reference_path).convert("RGB")

    img_input = img_input.resize(
        (128, 128), Image.Resampling.BICUBIC
    )
    img_reference = img_reference.resize(
        (128, 128), Image.Resampling.BICUBIC
    )

    img_input.save(os.path.join(sr_dir, filename))
    img_reference.save(os.path.join(hr_dir, filename))

print("Preprocessing completed!")
print("Input images:", len(os.listdir(sr_dir)))
print("Reference images:", len(os.listdir(hr_dir)))
