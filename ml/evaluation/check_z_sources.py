
from pathlib import Path
from collections import Counter
import re

folders = {
    "TRAINING": Path("datasets/alphabet/Dataset/Training/Z"),
    "VALIDATION": Path("datasets/alphabet/Dataset/Validation/Z")
}

for split, folder in folders.items():
    files = list(folder.glob("*"))

    groups = []

    for file in files:
        # Remove trailing numbers and separators
        prefix = re.sub(r"[\d_-]+$", "", file.stem)
        groups.append(prefix)

    counts = Counter(groups)

    print(f"\n========== {split} Z IMAGE SOURCES ==========")
    print("Total images:", len(files))
    print("Distinct filename groups:", len(counts))

    for name, count in counts.most_common():
        print(f"{name}: {count}")
