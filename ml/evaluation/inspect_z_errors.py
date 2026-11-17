
from pathlib import Path
from collections import Counter

import joblib
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from skimage.feature import hog

DATASET = Path("datasets/alphabet/Dataset/Validation/Z")
MODEL_PATH = Path("ml/models/random_forest.joblib")
OUTPUT = Path("ml/evaluation/z_misclassified_samples.png")

model = joblib.load(MODEL_PATH)

files = sorted(DATASET.glob("*"))

images = []
predictions = []

for file in files:
    try:
        image = Image.open(file).convert("L")
        image = image.resize((96, 96))

        image_array = np.asarray(image)

        features = hog(
            image_array,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

        prediction = model.predict(
            features.reshape(1, -1)
        )[0]

        images.append(image_array)
        predictions.append(prediction)

    except Exception as error:
        print("Skipped:", file, error)

print("\n========== Z PREDICTION COUNTS ==========")
print(Counter(predictions))

fig, axes = plt.subplots(4, 5, figsize=(13, 11))

for i, ax in enumerate(axes.flat):
    if i < len(images):
        ax.imshow(images[i], cmap="gray")
        ax.set_title(f"Actual: Z | Predicted: {predictions[i]}")
    ax.axis("off")

plt.tight_layout()
plt.savefig(OUTPUT, dpi=150)
print("\nContact sheet saved to:", OUTPUT)

plt.show()
