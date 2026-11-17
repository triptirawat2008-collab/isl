
from pathlib import Path
from PIL import Image
from collections import Counter

BASE = Path("datasets/alphabet/Dataset")

for split in ["Training", "Testing", "Validation"]:
    print(f"\n========== {split.upper()} ==========")

    dimensions = Counter()
    modes = Counter()
    total = 0
    corrupted = []

    for class_dir in sorted((BASE / split).iterdir()):
        if not class_dir.is_dir():
            continue

        for image_path in class_dir.glob("*"):
            if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue

            total += 1

            try:
                with Image.open(image_path) as img:
                    dimensions[img.size] += 1
                    modes[img.mode] += 1
                    img.verify()
            except Exception:
                corrupted.append(str(image_path))

    print("Total images:", total)
    print("Image dimensions:", dimensions.most_common(10))
    print("Colour modes:", modes)
    print("Corrupted images:", len(corrupted))

    if corrupted:
        print("Examples:", corrupted[:5])
