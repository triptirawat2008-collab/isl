
from pathlib import Path
import joblib

model_path = Path("ml/models/random_forest_landmarks_optimized.joblib")

print("\n========== SAMVAAD MODEL CHECK ==========")

if not model_path.exists():
    print("ERROR: Model file not found!")
    raise SystemExit(1)

model = joblib.load(model_path)

print("Model loaded:", type(model).__name__)
print("Expected features:", getattr(model, "n_features_in_", "Not available"))

if hasattr(model, "classes_"):
    print("Recognized classes:")
    print(model.classes_)

print("\n========== MODEL CHECK COMPLETE ==========")
