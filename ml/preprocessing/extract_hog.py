
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image
from skimage.feature import hog

BASE = Path("datasets/alphabet/Dataset")
OUTPUT = Path("ml/features")

IMAGE_SIZE = (96, 96)

SPLITS = ["Training", "Validation", "Testing"]

OUTPUT.mkdir(parents=True, exist_ok=True)


def extract_features(image_path):
    with Image.open(image_path) as image:
        image = image.convert("L")
        image = image.resize(IMAGE_SIZE)

        pixels = np.asarray(image, dtype=np.uint8)

    features = hog(
        pixels,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features.astype(np.float32)


for split in SPLITS:

    print(f"\n========== {split.upper()} ==========",
          flush=True)

    all_features = []
    all_labels = []
    errors = []

    class_counts = Counter()

    split_path = BASE / split

    class_dirs = sorted(
        folder for folder in split_path.iterdir()
        if folder.is_dir()
    )

    for class_dir in class_dirs:

        label = class_dir.name
        files = sorted(class_dir.iterdir())

        processed = 0

        for image_path in files:

            if image_path.suffix.lower() not in [
                ".jpg", ".jpeg", ".png"
            ]:
                continue

            try:
                features = extract_features(image_path)

                all_features.append(features)
                all_labels.append(label)

                processed += 1

            except Exception as error:
                errors.append(str(image_path))

        class_counts[label] = processed

        print(
            f"Class {label}: {processed} images processed",
            flush=True
        )

    X = np.asarray(all_features, dtype=np.float32)
    y = np.asarray(all_labels)

    output_file = OUTPUT / f"{split.lower()}_hog.npz"

    np.savez(
        output_file,
        X=X,
        y=y
    )

    print("\nSplit:", split)
    print("Feature matrix:", X.shape)
    print("Total processed:", len(y))
    print("Failed images:", len(errors))
    print("Class counts:", dict(class_counts))
    print("Saved to:", output_file)

    if errors:
        print("Failed file examples:", errors[:5])

print("\n========== FEATURE EXTRACTION COMPLETE ==========")
