import joblib
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, classification_report

test = np.load("ml/features/testing_landmarks.npz")
X, y = test["X"], test["y"]

models = [
    Path("ml/models/landmarks/random_forest.joblib"),
    Path("ml/models/random_forest_landmarks_optimized.joblib"),
]

print("=" * 70)
print("SAMVAAD - ACTUAL MODEL VS REPORTED TEST ACCURACY")
print("=" * 70)

for path in models:
    print("\nMODEL:", path)

    if not path.exists():
        print("FILE MISSING")
        continue

    model = joblib.load(path)

    print("Type:", type(model).__name__)
    print("Expected features:", getattr(model, "n_features_in_", "unknown"))
    print("Classes:", getattr(model, "classes_", "unknown"))

    if getattr(model, "n_features_in_", None) != X.shape[1]:
        print("FEATURE COUNT MISMATCH - SKIPPING")
        continue

    predictions = model.predict(X)

    print("Test samples:", len(y))
    print("Accuracy:", round(accuracy_score(y, predictions), 5))
    print("Macro F1:", round(f1_score(
        y, predictions, average="macro", zero_division=0
    ), 5))
    print("\nClassification report:")
    print(classification_report(y, predictions, zero_division=0))

print("\nAUDIT COMPLETE - NO FILES MODIFIED")
