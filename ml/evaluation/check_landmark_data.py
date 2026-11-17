
from pathlib import Path
import numpy as np
from collections import Counter

FILES = {
    "Training": Path("ml/features/training_landmarks.npz"),
    "Validation": Path("ml/features/validation_landmarks.npz"),
}

all_counts = {}

for split, path in FILES.items():
    print(f"\n========== {split.upper()} ==========")

    if not path.exists():
        print(f"File not found: {path}")
        continue

    data = np.load(path)
    X = data["X"]
    y = data["y"]

    counts = Counter(y.tolist())
    all_counts[split] = counts

    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)
    print("Number of classes:", len(counts))
    print("Total samples:", len(y))
    print("\nSamples per letter:")

    for letter in sorted(counts):
        print(f"{letter}: {counts[letter]}")

    print("\nMissing letters:",
          sorted(set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") - set(counts)))

if "Training" in all_counts and "Validation" in all_counts:
    print("\n========== CLASS BALANCE COMPARISON ==========")
    print(f"{'Letter':<10}{'Training':<15}{'Validation':<15}")

    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        print(
            f"{letter:<10}"
            f"{all_counts['Training'].get(letter, 0):<15}"
            f"{all_counts['Validation'].get(letter, 0):<15}"
        )
