
from pathlib import Path
import time
import gc
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score
)

BASE = Path("ml")
FEATURES = BASE / "features"
MODELS = BASE / "models"
EVAL = BASE / "evaluation"

MODELS.mkdir(exist_ok=True, parents=True)
EVAL.mkdir(exist_ok=True, parents=True)

# Eight deliberately selected configurations.
PARAMS = [
    {"n_estimators": 50, "max_depth": None,
     "min_samples_split": 2, "min_samples_leaf": 1,
     "max_features": "sqrt", "criterion": "gini"},

    {"n_estimators": 100, "max_depth": None,
     "min_samples_split": 2, "min_samples_leaf": 1,
     "max_features": "sqrt", "criterion": "gini"},

    {"n_estimators": 150, "max_depth": None,
     "min_samples_split": 2, "min_samples_leaf": 1,
     "max_features": "sqrt", "criterion": "gini"},

    {"n_estimators": 100, "max_depth": 25,
     "min_samples_split": 2, "min_samples_leaf": 1,
     "max_features": "sqrt", "criterion": "gini"},

    {"n_estimators": 100, "max_depth": 35,
     "min_samples_split": 2, "min_samples_leaf": 1,
     "max_features": "sqrt", "criterion": "gini"},

    {"n_estimators": 100, "max_depth": None,
     "min_samples_split": 5, "min_samples_leaf": 2,
     "max_features": "sqrt", "criterion": "gini"},

    {"n_estimators": 100, "max_depth": None,
     "min_samples_split": 2, "min_samples_leaf": 1,
     "max_features": "sqrt", "criterion": "entropy"},

    {"n_estimators": 100, "max_depth": 25,
     "min_samples_split": 5, "min_samples_leaf": 2,
     "max_features": "sqrt", "criterion": "entropy"},
]


def run(feature_type):

    print(f"\n========== {feature_type.upper()} RANDOM FOREST ==========",
          flush=True)

    train = np.load(FEATURES / f"training_{feature_type}.npz")
    val = np.load(FEATURES / f"validation_{feature_type}.npz")

    X_train, y_train = train["X"], train["y"]
    X_val, y_val = val["X"], val["y"]

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)

    csv = EVAL / f"random_forest_{feature_type}_trials.csv"
    model_path = MODELS / f"random_forest_{feature_type}_optimized.joblib"

    results = []
    completed = set()

    if csv.exists():
        old = pd.read_csv(csv)
        results = old.to_dict("records")
        completed = set(old["Parameters"].tolist())
        print("Existing completed trials:", len(completed))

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

        model = RandomForestClassifier(
            **params,
            random_state=42,
            n_jobs=-1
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

        print(f"Train accuracy: {train_acc:.4f}")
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
    print("\nALL RANDOM FOREST EXPERIMENTS COMPLETE!")
