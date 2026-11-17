
from pathlib import Path
import time
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

FEATURE_DIR = Path("ml/features")
MODEL_DIR = Path("ml/models/landmarks")
RESULT_DIR = Path("ml/evaluation")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("========== LOADING LANDMARK DATA ==========")

train = np.load(FEATURE_DIR / "training_landmarks.npz")
val = np.load(FEATURE_DIR / "validation_landmarks.npz")

X_train, y_train = train["X"], train["y"]
X_val, y_val = val["X"], val["y"]

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Classes:", len(np.unique(y_train)))

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    ),

    "SVM RBF": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1,
            gamma="scale",
            class_weight="balanced"
        ))
    ]),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            metric="euclidean",
            n_jobs=-1
        ))
    ]),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1,
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        criterion="gini",
        max_depth=None,
        class_weight="balanced",
        random_state=42
    )
}

results = []

for name, model in models.items():

    print(f"\n========== TRAINING {name.upper()} ==========")

    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    start = time.perf_counter()
    predictions = model.predict(X_val)
    prediction_time = time.perf_counter() - start

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, average="macro", zero_division=0
    )
    recall = recall_score(
        y_val, predictions, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, average="macro", zero_division=0
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1: {f1:.4f}")
    print(f"Training time: {training_time:.2f}s")
    print(f"Prediction time: {prediction_time:.2f}s")

    print("\nClassification Report:")
    print(classification_report(
        y_val, predictions, zero_division=0
    ))

    safe_name = name.lower().replace(" ", "_")
    model_path = MODEL_DIR / f"{safe_name}.joblib"
    joblib.dump(model, model_path)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": f1,
        "Training Time (s)": training_time,
        "Prediction Time (s)": prediction_time
    })

    print("Saved:", model_path)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="Macro F1", ascending=False
)

output_file = RESULT_DIR / "landmark_model_comparison.csv"
results_df.to_csv(output_file, index=False)

print("\n========== FINAL LANDMARK COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nResults saved:", output_file)
print("\nALL LANDMARK CLASSIFIERS COMPLETED!")
