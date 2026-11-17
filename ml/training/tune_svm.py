
import os
import time
import ast
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.svm import LinearSVC, SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path("ml")
FEATURES = ROOT / "features"
EVALUATION = ROOT / "evaluation"
MODELS = ROOT / "models"

EVALUATION.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

# HOG: efficient linear SVM configurations
HOG_PARAMS = [
    {"C": 0.01},
    {"C": 0.1},
    {"C": 1.0},
    {"C": 10.0}
]

# Landmarks: linear, RBF and polynomial configurations
LANDMARK_PARAMS = [
    {"kernel": "linear", "C": 0.1},
    {"kernel": "linear", "C": 1.0},
    {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
    {"kernel": "rbf", "C": 10.0, "gamma": "scale"},
    {"kernel": "poly", "C": 1.0, "degree": 2, "gamma": "scale"},
    {"kernel": "poly", "C": 1.0, "degree": 3, "gamma": "scale"}
]


def load_data(name):
    train = np.load(FEATURES / f"training_{name}.npz")
    val = np.load(FEATURES / f"validation_{name}.npz")

    return train["X"], train["y"], val["X"], val["y"]


def build_model(feature_type, params):
    if feature_type == "hog":
        return LinearSVC(
            C=params["C"],
            max_iter=10000,
            dual="auto",
            random_state=42
        )

    if params["kernel"] == "linear":
        classifier = LinearSVC(
            C=params["C"],
            max_iter=10000,
            dual="auto",
            random_state=42
        )
    else:
        classifier = SVC(
            **params,
            cache_size=1000
        )

    return make_pipeline(
        StandardScaler(),
        classifier
    )


def evaluate(model, X_train, y_train, X_val, y_val):
    start = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start

    start = time.time()
    train_pred = model.predict(X_train)
    train_prediction_time = time.time() - start

    start = time.time()
    val_pred = model.predict(X_val)
    val_prediction_time = time.time() - start

    return {
        "Training Accuracy": accuracy_score(y_train, train_pred),
        "Validation Accuracy": accuracy_score(y_val, val_pred),
        "Macro Precision": precision_score(
            y_val, val_pred, average="macro", zero_division=0
        ),
        "Macro Recall": recall_score(
            y_val, val_pred, average="macro", zero_division=0
        ),
        "Macro F1": f1_score(
            y_val, val_pred, average="macro", zero_division=0
        ),
        "Training Time (s)": training_time,
        "Training Prediction Time (s)": train_prediction_time,
        "Validation Prediction Time (s)": val_prediction_time,
        "Generalization Gap": (
            accuracy_score(y_train, train_pred)
            - accuracy_score(y_val, val_pred)
        )
    }


def run_experiment(feature_type, params_list):
    print(f"\n========== SVM: {feature_type.upper()} ==========")

    X_train, y_train, X_val, y_val = load_data(feature_type)

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)

    csv_path = EVALUATION / f"svm_{feature_type}_trials.csv"
    model_path = MODELS / f"svm_{feature_type}_optimized.joblib"

    completed = []

    if csv_path.exists():
        old = pd.read_csv(csv_path)
        completed = old["Parameters"].tolist()
        results = old.to_dict("records")
        print(f"Resuming: {len(completed)} completed trials")
    else:
        results = []

    best_f1 = max(
        [r["Macro F1"] for r in results],
        default=-1
    )

    for i, params in enumerate(params_list, start=1):
        params_text = str(params)

        if params_text in completed:
            print(f"\nTrial {i} already completed. Skipping.")
            continue

        print(f"\n========== TRIAL {i}/{len(params_list)} ==========")
        print(params)

        model = build_model(feature_type, params)

        try:
            metrics = evaluate(
                model, X_train, y_train, X_val, y_val
            )

            row = {
                "Feature Type": feature_type,
                "Trial": i,
                "Parameters": params_text,
                **metrics
            }

            results.append(row)
            pd.DataFrame(results).to_csv(csv_path, index=False)

            print(f"Training accuracy: {metrics['Training Accuracy']:.4f}")
            print(f"Validation accuracy: {metrics['Validation Accuracy']:.4f}")
            print(f"Macro F1: {metrics['Macro F1']:.4f}")
            print(f"Training time: {metrics['Training Time (s)']:.2f}s")
            print(
                "Validation prediction time: "
                f"{metrics['Validation Prediction Time (s)']:.2f}s"
            )

            if metrics["Macro F1"] > best_f1:
                best_f1 = metrics["Macro F1"]
                joblib.dump(model, model_path)
                print("BEST MODEL SAVED!")

        except Exception as error:
            print("TRIAL FAILED:", error)

    if results:
        df = pd.DataFrame(results)
        df = df.sort_values("Macro F1", ascending=False)

        print("\n========== TOP RESULTS ==========")
        print(df.head(6).to_string(index=False))
        print(f"\nBest Macro F1: {df.iloc[0]['Macro F1']:.4f}")
        print("Saved:", csv_path)
        print("Best model:", model_path)


if __name__ == "__main__":
    run_experiment("hog", HOG_PARAMS)
    run_experiment("landmarks", LANDMARK_PARAMS)

    print("\nALL SVM EXPERIMENTS COMPLETE!")
