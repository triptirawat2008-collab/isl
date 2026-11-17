
from pathlib import Path
import time
import gc
import joblib
import numpy as np
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path("ml")
FEATURES = BASE / "features"
MODELS = BASE / "models"
EVAL = BASE / "evaluation"

MODELS.mkdir(exist_ok=True, parents=True)
EVAL.mkdir(exist_ok=True, parents=True)

PARAMS = [
    {"n_neighbors": 3, "weights": "uniform", "metric": "euclidean"},
    {"n_neighbors": 5, "weights": "uniform", "metric": "euclidean"},
    {"n_neighbors": 7, "weights": "uniform", "metric": "euclidean"},
    {"n_neighbors": 9, "weights": "uniform", "metric": "euclidean"},
    {"n_neighbors": 5, "weights": "distance", "metric": "euclidean"},
    {"n_neighbors": 7, "weights": "distance", "metric": "euclidean"},
    {"n_neighbors": 5, "weights": "uniform", "metric": "manhattan"},
    {"n_neighbors": 5, "weights": "distance", "metric": "manhattan"},
]


def run(feature_type):

    print(f"\n========== KNN: {feature_type.upper()} ==========",
          flush=True)

    train = np.load(FEATURES / f"training_{feature_type}.npz")
    val = np.load(FEATURES / f"validation_{feature_type}.npz")

    X_train, y_train = train["X"], train["y"]
    X_val, y_val = val["X"], val["y"]

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)

    csv = EVAL / f"knn_{feature_type}_trials.csv"
    model_path = MODELS / f"knn_{feature_type}_optimized.joblib"

    results = []
    completed = set()

    if csv.exists():
        old = pd.read_csv(csv)
        results = old.to_dict("records")
        completed = set(old["Parameters"].tolist())
        print("Existing trials:", len(completed))

    best_f1 = max(
        [float(r["Macro F1"]) for r in results],
        default=-1
    )

    for i, params in enumerate(PARAMS, 1):

        parameter_text = str(params)

        if parameter_text in completed:
            print(f"Skipping completed trial {i}")
            continue

        print(f"\n========== TRIAL {i}/8 ==========")
        print(params, flush=True)

        # Standardize features using training data only.
        model = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(**params, n_jobs=-1)
        )

        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - start

        start = time.perf_counter()
        train_pred = model.predict(X_train)
        train_pred_time = time.perf_counter() - start

        train_acc = accuracy_score(y_train, train_pred)

        start = time.perf_counter()
        pred = model.predict(X_val)
        pred_time = time.perf_counter() - start

        acc = accuracy_score(y_val, pred)
        precision = precision_score(
            y_val, pred, average="macro", zero_division=0
        )
        recall = recall_score(
            y_val, pred, average="macro", zero_division=0
        )
        f1 = f1_score(
            y_val, pred, average="macro", zero_division=0
        )

        row = {
            "Feature Type": feature_type,
            "Trial": i,
            "Parameters": parameter_text,
            "Training Accuracy": train_acc,
            "Validation Accuracy": acc,
            "Macro Precision": precision,
            "Macro Recall": recall,
            "Macro F1": f1,
            "Training Time (s)": train_time,
            "Training Prediction Time (s)": train_pred_time,
            "Validation Prediction Time (s)": pred_time,
            "Generalization Gap": train_acc - acc
        }

        results.append(row)

        pd.DataFrame(results).sort_values(
            "Macro F1", ascending=False
        ).to_csv(csv, index=False)

        print(f"Training accuracy: {train_acc:.4f}")
        print(f"Validation accuracy: {acc:.4f}")
        print(f"Macro F1: {f1:.4f}")
        print(f"Training time: {train_time:.2f}s")
        print(f"Prediction time: {pred_time:.2f}s")

        if f1 > best_f1:
            best_f1 = f1
            joblib.dump(model, model_path)
            print("BEST MODEL SAVED!", flush=True)

        completed.add(parameter_text)

        del model, train_pred, pred
        gc.collect()

    final = pd.DataFrame(results).sort_values(
        "Macro F1", ascending=False
    )

    final.to_csv(csv, index=False)

    print("\nTOP RESULTS:")
    print(final.head(5).to_string(index=False))
    print("\nBest validation Macro F1:", round(best_f1, 4))
    print("Saved:", csv)


if __name__ == "__main__":
    run("hog")
    run("landmarks")
    print("\nALL KNN EXPERIMENTS COMPLETE!")
