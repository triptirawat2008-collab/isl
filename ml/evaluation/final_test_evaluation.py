
from pathlib import Path
import numpy as np
import joblib
import csv

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# -----------------------------
# PATHS
# -----------------------------
FEATURE_PATH = Path("ml/features/testing_landmarks.npz")
MODEL_PATH = Path("ml/models/random_forest_landmarks_optimized.joblib")
OUTPUT_DIR = Path("ml/evaluation")

TOTAL_TEST_IMAGES = 5200

# -----------------------------
# LOAD TEST DATA
# -----------------------------
print("\n========== LOADING TEST DATA ==========")

data = np.load(FEATURE_PATH)

X_test = data["X"]
y_test = data["y"]

print("Test features:", X_test.shape)
print("Test labels:", y_test.shape)

# -----------------------------
# LOAD TRAINED MODEL
# -----------------------------
print("\n========== LOADING OPTIMIZED MODEL ==========")

model = joblib.load(MODEL_PATH)

print("Model loaded:", MODEL_PATH)

# -----------------------------
# PREDICTION
# -----------------------------
print("\n========== TESTING MODEL ==========")

y_pred = model.predict(X_test)

# -----------------------------
# CLASSIFICATION METRICS
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)

recall = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)

f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

correct = int(np.sum(y_test == y_pred))
detected = len(y_test)
failed = TOTAL_TEST_IMAGES - detected

detection_coverage = detected / TOTAL_TEST_IMAGES
end_to_end_accuracy = correct / TOTAL_TEST_IMAGES

# -----------------------------
# DISPLAY RESULTS
# -----------------------------
print("\n========== FINAL TEST RESULTS ==========")

print(f"Total test images:          {TOTAL_TEST_IMAGES}")
print(f"Successfully detected:      {detected}")
print(f"Failed/no hand:              {failed}")

print(f"\nHand detection coverage:    {detection_coverage:.4f}")
print(f"Correct classifications:    {correct}")

print("\n--- Classifier metrics (detected images only) ---")
print(f"Accuracy:                    {accuracy:.4f}")
print(f"Macro Precision:             {precision:.4f}")
print(f"Macro Recall:                {recall:.4f}")
print(f"Macro F1:                    {f1:.4f}")

print("\n--- Overall system performance ---")
print(f"End-to-end accuracy:         {end_to_end_accuracy:.4f}")

print("\n========== CLASSIFICATION REPORT ==========")
report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)
print(report)

# -----------------------------
# SAVE RESULTS
# -----------------------------
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results_file = OUTPUT_DIR / "final_landmark_rf_test_results.txt"

with open(results_file, "w", encoding="utf-8") as file:
    file.write("FINAL LANDMARK RANDOM FOREST TEST RESULTS\n")
    file.write("=" * 50 + "\n\n")

    file.write(f"Total test images: {TOTAL_TEST_IMAGES}\n")
    file.write(f"Successfully detected: {detected}\n")
    file.write(f"Failed/no hand: {failed}\n")
    file.write(f"Detection coverage: {detection_coverage:.4f}\n")
    file.write(f"Correct classifications: {correct}\n\n")

    file.write("CLASSIFIER METRICS (DETECTED IMAGES ONLY)\n")
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Macro Precision: {precision:.4f}\n")
    file.write(f"Macro Recall: {recall:.4f}\n")
    file.write(f"Macro F1: {f1:.4f}\n\n")

    file.write(f"End-to-end accuracy: {end_to_end_accuracy:.4f}\n\n")
    file.write("CLASSIFICATION REPORT\n")
    file.write(report)

# Save confusion matrix
labels = np.unique(y_test)
matrix = confusion_matrix(y_test, y_pred, labels=labels)

matrix_file = OUTPUT_DIR / "final_landmark_rf_confusion_matrix.csv"

with open(matrix_file, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["Actual/Predicted"] + list(labels))

    for label, row in zip(labels, matrix):
        writer.writerow([label] + list(row))

# Save compact metrics CSV
metrics_file = OUTPUT_DIR / "final_landmark_rf_test_metrics.csv"

with open(metrics_file, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["Metric", "Value"])

    writer.writerow(["Total test images", TOTAL_TEST_IMAGES])
    writer.writerow(["Successfully detected", detected])
    writer.writerow(["Failed/no hand", failed])
    writer.writerow(["Detection coverage", detection_coverage])
    writer.writerow(["Correct classifications", correct])
    writer.writerow(["Classifier accuracy", accuracy])
    writer.writerow(["Macro precision", precision])
    writer.writerow(["Macro recall", recall])
    writer.writerow(["Macro F1", f1])
    writer.writerow(["End-to-end accuracy", end_to_end_accuracy])

print("\n========== FILES SAVED ==========")
print(results_file)
print(metrics_file)
print(matrix_file)

print("\nFINAL TEST EVALUATION COMPLETED!")
