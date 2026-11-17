
from pathlib import Path
import time
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

FEATURE_DIR = Path("ml/features")
RESULT_DIR = Path("ml/evaluation")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = RESULT_DIR / "hog_hyperparameter_trials.csv"

train = np.load(FEATURE_DIR / "training_hog.npz")
val = np.load(FEATURE_DIR / "validation_hog.npz")

X_train, y_train = train["X"], train["y"]
X_val, y_val = val["X"], val["y"]

results = []

def evaluate(name, trial_id, parameters, model):
    print(f"\n========== {trial_id}: {name} ==========")
    print("Parameters:", parameters)

    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    train_pred = model.predict(X_train)

    start = time.perf_counter()
    val_pred = model.predict(X_val)
    prediction_time = time.perf_counter() - start

    train_accuracy = accuracy_score(y_train, train_pred)
    accuracy = accuracy_score(y_val, val_pred)
    precision = precision_score(
        y_val, val_pred, average="macro", zero_division=0
    )
    recall = recall_score(
        y_val, val_pred, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_val, val_pred, average="macro", zero_division=0
    )

    row = {
        "Feature Type": "HOG",
        "Algorithm": name,
        "Trial ID": trial_id,
        "Parameters": str(parameters),
        "Training Accuracy": train_accuracy,
        "Validation Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": f1,
        "Training Time (s)": training_time,
        "Prediction Time (s)": prediction_time,
        "Generalization Gap": train_accuracy - accuracy
    }

    results.append(row)

    pd.DataFrame(results).to_csv(OUTPUT, index=False)

    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Validation Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {f1:.4f}")
    print(f"Training Time: {training_time:.2f}s")
    print(f"Generalization Gap: {train_accuracy - accuracy:.4f}")
    print("Trial saved to CSV.")

# =====================================
# LOGISTIC REGRESSION EXPERIMENTS
# =====================================

for index, c_value in enumerate(
    [0.001, 0.01, 0.1, 1, 10], start=1
):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=c_value,
            max_iter=2000,
            solver="lbfgs",
            random_state=42
        ))
    ])

    evaluate(
        "Logistic Regression",
        f"LR_{index:02d}",
        {"C": c_value, "max_iter": 2000, "solver": "lbfgs"},
        model
    )

# =====================================
# DECISION TREE EXPERIMENTS
# =====================================

trial_number = 1

for criterion in ["gini", "entropy"]:
    for depth in [5, 10, 15, 20]:

        model = DecisionTreeClassifier(
            criterion=criterion,
            max_depth=depth,
            random_state=42
        )

        evaluate(
            "Decision Tree",
            f"DT_{trial_number:02d}",
            {
                "criterion": criterion,
                "max_depth": depth,
                "splitter": "best"
            },
            model
        )

        trial_number += 1

print("\n========== FINAL HOG TUNING RESULTS ==========")

df = pd.read_csv(OUTPUT)

print(
    df.sort_values(
        "Validation Accuracy",
        ascending=False
    ).to_string(index=False)
)

print("\nResults saved:", OUTPUT)
print("\nALL HOG TUNING EXPERIMENTS COMPLETED!")
