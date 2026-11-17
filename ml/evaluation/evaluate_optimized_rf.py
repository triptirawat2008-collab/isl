
from pathlib import Path
import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("\n========== LOADING MODEL ==========")

model = joblib.load(
    "ml/models/random_forest_optimized.joblib"
)

data = np.load("ml/features/validation_hog.npz")

X_val = data["X"]
y_val = data["y"]

print("Validation data:", X_val.shape)

print("\n========== EVALUATING ==========")

predictions = model.predict(X_val)

print("Accuracy:", round(accuracy_score(y_val, predictions), 4))
print("Macro Precision:", round(
    precision_score(y_val, predictions, average="macro", zero_division=0), 4
))
print("Macro Recall:", round(
    recall_score(y_val, predictions, average="macro", zero_division=0), 4
))
print("Macro F1:", round(
    f1_score(y_val, predictions, average="macro", zero_division=0), 4
))

print("\nEvaluation complete!")
