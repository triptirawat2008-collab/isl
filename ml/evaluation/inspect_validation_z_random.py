
from pathlib import Path
import random
import matplotlib.pyplot as plt
from PIL import Image

folder = Path("datasets/alphabet/Dataset/Validation/Z")
files = sorted(folder.glob("*"))

random.seed(42)
samples = random.sample(files, min(25, len(files)))

fig, axes = plt.subplots(5, 5, figsize=(14, 12))

for i, ax in enumerate(axes.flat):
    if i < len(samples):
        image = Image.open(samples[i]).convert("L")
        ax.imshow(image, cmap="gray")
        ax.set_title(samples[i].name, fontsize=8)
    ax.axis("off")

plt.tight_layout()
plt.savefig(
    "ml/evaluation/validation_z_random.png",
    dpi=150
)
plt.show()
