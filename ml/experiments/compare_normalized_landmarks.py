from pathlib import Path
import cv2
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score

TRAIN_FILE = Path("ml/features/training_landmarks.npz")
VAL_FILE = Path("ml/features/validation_landmarks.npz")
BASELINE_MODEL = Path("ml/models/landmarks/random_forest.joblib")
OUTPUT_MODEL = Path("ml/experiments/random_forest_normalized.joblib")

def normalize_sample(features, image_path):
    """Normalize both hands using one shared bounding box."""
    result = features.reshape(2, 21, 3).copy()

    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)

    height, width = image.shape[:2]
    aspect = width / height

    active = []
    for hand in result:
        if np.any(hand[:, :2] != 0):
            hand[:, 0] *= aspect
            hand[:, 2] *= aspect
            active.append(hand)

    if not active:
        return features.copy()

    all_points = np.concatenate(active, axis=0)
    min_x = all_points[:, 0].min()
    max_x = all_points[:, 0].max()
    min_y = all_points[:, 1].min()
    max_y = all_points[:, 1].max()

    scale = max(max_x - min_x, max_y - min_y)

    if scale < 1e-8:
        return features.copy()

    for hand in result:
        if np.any(hand[:, :2] != 0):
            hand[:, 0] = (hand[:, 0] - min_x) / scale
            hand[:, 1] = (hand[:, 1] - min_y) / scale
            hand[:, 2] /= scale

    return result.reshape(126).astype(np.float32)

def load_normalized(path):
    data = np.load(path)
    X = data["X"]
    y = data["y"]
    paths = data["paths"]

    if len(X) != len(paths):
        raise ValueError(f"Feature/path count mismatch in {path}")

    output = np.empty_like(X, dtype=np.float32)

    for i, (features, image_path) in enumerate(zip(X, paths)):
        output[i] = normalize_sample(features, image_path)

        if (i + 1) % 2000 == 0:
            print(f"{path.name}: {i + 1}/{len(X)}")

    return output, y

print("=" * 65)
print("SAMVAAD - NORMALIZED LANDMARK EXPERIMENT")
print("=" * 65)

print("\nLoading and normalizing training data...")
X_train, y_train = load_normalized(TRAIN_FILE)

print("\nLoading and normalizing validation data...")
X_val, y_val = load_normalized(VAL_FILE)

print("\nTraining experimental Random Forest...")
model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    max_features="sqrt",
    max_depth=None,
    criterion="gini",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("\nLoading original model...")
baseline = joblib.load(BASELINE_MODEL)

original_predictions = baseline.predict(
    np.load(VAL_FILE)["X"]
)
new_predictions = model.predict(X_val)

for name, predictions in [
    ("ORIGINAL MODEL", original_predictions),
    ("NORMALIZED MODEL", new_predictions)
]:
    print("\n" + "-" * 50)
    print(name)
    print("-" * 50)
    print("Accuracy:", round(accuracy_score(y_val, predictions), 5))
    print("Macro F1:", round(f1_score(y_val, predictions, average="macro"), 5))
    print("Macro recall:", round(recall_score(y_val, predictions, average="macro"), 5))

    mask = y_val == "A"
    if np.any(mask):
        print("A recall:", round(
            np.mean(predictions[mask] == y_val[mask]), 5
        ))

OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, OUTPUT_MODEL)

print("\nExperimental model saved to:", OUTPUT_MODEL)
print("Original model and feature files were not modified.")
print("\nEXPERIMENT COMPLETED")
