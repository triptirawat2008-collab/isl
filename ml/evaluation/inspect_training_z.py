
from pathlib import Path
import random
import matplotlib.pyplot as plt
from PIL import Image

folder = Path("datasets/alphabet/Dataset/Training/Z")
files = sorted(folder.glob("*"))

random.seed(42)
sample_files = random.sample(files, min(25, len(files)))

print("Total training Z images:", len(files))
print("Randomly selected images:", len(sample_files))

fig, axes = plt.subplots(5, 5, figsize=(14, 12))

for i, ax in enumerate(axes.flat):
    if i < len(sample_files):
        image = Image.open(sample_files[i]).convert("L")
        ax.imshow(image, cmap="gray")
        ax.set_title(sample_files[i].name, fontsize=8)
    ax.axis("off")

plt.tight_layout()
plt.savefig(
    "ml/evaluation/training_z_random_samples.png",
    dpi=150
)
plt.show()
