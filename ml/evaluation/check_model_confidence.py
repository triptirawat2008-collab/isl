from pathlib import Path
import joblib
import numpy as np

MODEL_PATH = Path("ml/models/random_forest_landmarks_optimized.joblib")
TEST_PATH = Path("ml/features/testing_landmarks.npz")

model = joblib.load(MODEL_PATH)
data = np.load(TEST_PATH)

X = data["X"]
y = data["y"]

probabilities = model.predict_proba(X)
predictions = model.classes_[np.argmax(probabilities, axis=1)]
confidence = np.max(probabilities, axis=1)

correct = predictions == y

print("\n========== MODEL CONFIDENCE ==========")
print(f"Samples:              {len(X)}")
print(f"Correct:              {correct.sum()}")
print(f"Incorrect:            {(~correct).sum()}")

print("\n--- All predictions ---")
print(f"Mean confidence:      {confidence.mean():.4f}")
print(f"Median confidence:    {np.median(confidence):.4f}")
print(f"Min confidence:       {confidence.min():.4f}")
print(f"Max confidence:       {confidence.max():.4f}")

print("\n--- Correct predictions ---")
print(f"Mean confidence:      {confidence[correct].mean():.4f}")
print(f"Median confidence:    {np.median(confidence[correct]):.4f}")

print("\n--- Incorrect predictions ---")
print(f"Mean confidence:      {confidence[~correct].mean():.4f}")
print(f"Median confidence:    {np.median(confidence[~correct]):.4f}")

print("\n--- Confidence buckets ---")
for threshold in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    mask = confidence >= threshold

    if mask.sum() == 0:
        continue

    accuracy = correct[mask].mean()

    print(
        f">= {threshold:.2f}: "
        f"{mask.sum():4d} samples, "
        f"accuracy={accuracy:.4f}"
    )

print("\n--- Lowest-confidence examples ---")

lowest = np.argsort(confidence)[:20]

for i in lowest:
    print(
        f"index={i:4d} "
        f"true={y[i]} "
        f"pred={predictions[i]} "
        f"confidence={confidence[i]:.4f}"
    )

print("\n========== COMPLETE ==========")
