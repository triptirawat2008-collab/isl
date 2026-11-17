
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix, classification_report

FEATURES = Path("ml/features")
MODEL_PATH = Path("ml/models/random_forest.joblib")
OUTPUT = Path("ml/evaluation")

data = np.load(FEATURES / "validation_hog.npz")
X = data["X"]
y_true = data["y"]

model = joblib.load(MODEL_PATH)
y_pred = model.predict(X)

labels = sorted(np.unique(y_true))

cm = confusion_matrix(y_true, y_pred, labels=labels)

matrix_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

matrix_df.to_csv(OUTPUT / "random_forest_confusion_matrix.csv")

print("\n========== LETTERS WITH LOW RECALL ==========")

report = classification_report(
    y_true,
    y_pred,
    output_dict=True,
    zero_division=0
)

for letter in labels:
    recall = report[letter]["recall"]
    if recall < 0.70:
        print(f"{letter}: recall = {recall:.2%}")

print("\n========== WHERE IS Z BEING PREDICTED? ==========")

z_index = labels.index("Z")
z_predictions = cm[z_index]

for index in np.argsort(z_predictions)[::-1]:
    if z_predictions[index] > 0:
        print(
            f"Actual Z predicted as {labels[index]}: "
            f"{z_predictions[index]} images"
        )

print("\nConfusion matrix saved to:")
print(OUTPUT / "random_forest_confusion_matrix.csv")
