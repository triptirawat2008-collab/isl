
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

BASE = Path("ml")
FEATURES = BASE / "features"
MODELS = BASE / "models"
EVALUATION = BASE / "evaluation"

MODELS.mkdir(parents=True, exist_ok=True)
EVALUATION.mkdir(parents=True, exist_ok=True)


def load_data(split):
    data = np.load(FEATURES / f"{split}_hog.npz")

    X = data["X"].astype(np.float32)
    y = data["y"]

    print(f"{split}: X={X.shape}, y={y.shape}")
    return X, y


print("\n========== LOADING DATA ==========")

X_train, y_train = load_data("training")
X_val, y_val = load_data("validation")

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        max_features="sqrt",
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        weights="distance",
        metric="euclidean",
        n_jobs=-1
    ),

    "Linear SVM": make_pipeline(
        StandardScaler(with_mean=False),
        LinearSVC(
            C=1.0,
            dual="auto",
            max_iter=10000,
            random_state=42
        )
    )
}

results = []

for name, model in models.items():

    print(f"\n========== TRAINING {name.upper()} ==========",
          flush=True)

    start = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start

    print(f"Training time: {training_time:.2f} seconds")
    print("Predicting validation data...", flush=True)

    prediction_start = time.time()

    y_pred = model.predict(X_val)

    prediction_time = time.time() - prediction_start

    accuracy = accuracy_score(y_val, y_pred)
    precision = precision_score(
        y_val, y_pred, average="macro", zero_division=0
    )
    recall = recall_score(
        y_val, y_pred, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_val, y_pred, average="macro", zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": f1,
        "Training Time (seconds)": training_time,
        "Prediction Time (seconds)": prediction_time
    })

    print("\nClassification report:")
    print(classification_report(
        y_val,
        y_pred,
        zero_division=0
    ))

    model_path = MODELS / (
        name.lower().replace(" ", "_") + ".joblib"
    )

    joblib.dump(model, model_path)

    print("Model saved:", model_path)

    del y_pred


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1",
    ascending=False
)

results_path = EVALUATION / "model_comparison.csv"
results_df.to_csv(results_path, index=False)

print("\n========== FINAL MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nResults saved to:", results_path)
print("\n========== EXPERIMENT COMPLETE ==========")
