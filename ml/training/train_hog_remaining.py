
from pathlib import Path
import time
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

FEATURE_DIR = Path("ml/features")
MODEL_DIR = Path("ml/models/hog")
RESULT_DIR = Path("ml/evaluation")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("========== LOADING HOG DATA ==========")

train = np.load(FEATURE_DIR / "training_hog.npz")
val = np.load(FEATURE_DIR / "validation_hog.npz")

X_train = train["X"]
X_val = val["X"]

encoder = LabelEncoder()
y_train = encoder.fit_transform(train["y"])
y_val = encoder.transform(val["y"])

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Number of classes:", len(encoder.classes_))

joblib.dump(encoder, MODEL_DIR / "label_encoder.joblib")

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1,
            max_iter=2000,
            solver="lbfgs",
            random_state=42
        ))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        criterion="gini",
        max_depth=None,
        random_state=42
    )
}

results = []

for name, model in models.items():

    print(f"\n========== {name.upper()} ==========")

    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    train_predictions = model.predict(X_train)

    start = time.perf_counter()
    predictions = model.predict(X_val)
    prediction_time = time.perf_counter() - start

    train_accuracy = accuracy_score(
        y_train, train_predictions
    )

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

    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Validation Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1: {f1:.4f}")
    print(f"Training Time: {training_time:.2f}s")
    print(f"Prediction Time: {prediction_time:.4f}s")
    print(f"Generalization Gap: {train_accuracy - accuracy:.4f}")

    safe_name = name.lower().replace(" ", "_")
    model_path = MODEL_DIR / f"{safe_name}.joblib"
    joblib.dump(model, model_path)

    results.append({
        "Feature Type": "HOG",
        "Model": name,
        "Training Accuracy": train_accuracy,
        "Validation Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": f1,
        "Training Time (s)": training_time,
        "Prediction Time (s)": prediction_time,
        "Generalization Gap": train_accuracy - accuracy
    })

    print("Saved model:", model_path)

results_df = pd.DataFrame(results)

output_file = RESULT_DIR / "hog_remaining_results.csv"
results_df.to_csv(output_file, index=False)

print("\n========== HOG EXPERIMENT RESULTS ==========")
print(results_df.to_string(index=False))
print("\nSaved results:", output_file)
print("\nHOG EXPERIMENTS COMPLETED!")
