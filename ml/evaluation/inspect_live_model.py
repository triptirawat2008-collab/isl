from pathlib import Path
import joblib
import numpy as np

MODEL_PATH = Path("ml/models/random_forest_landmarks_optimized.joblib")
TEST_PATH = Path("ml/features/testing_landmarks.npz")

print("\n========== MODEL INSPECTION ==========")

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model = joblib.load(MODEL_PATH)

print(f"Model type:          {type(model).__name__}")
print(f"Expected features:   {model.n_features_in_}")
print(f"Number of classes:   {len(model.classes_)}")
print(f"Classes:              {list(model.classes_)}")

if hasattr(model, "n_estimators"):
    print(f"Number of trees:     {model.n_estimators}")

if hasattr(model, "max_depth"):
    print(f"Max depth:           {model.max_depth}")

if hasattr(model, "min_samples_split"):
    print(f"Min samples split:   {model.min_samples_split}")

if hasattr(model, "min_samples_leaf"):
    print(f"Min samples leaf:    {model.min_samples_leaf}")


# --------------------------------------------------
# LOAD TEST FEATURES
# --------------------------------------------------

print("\n========== TEST FEATURE DATA ==========")

data = np.load(TEST_PATH)

X = data["X"]
y = data["y"]

print(f"X shape:             {X.shape}")
print(f"y shape:             {y.shape}")
print(f"X dtype:             {X.dtype}")

print(f"\nOverall feature min: {X.min():.6f}")
print(f"Overall feature max: {X.max():.6f}")
print(f"Overall feature mean:{X.mean():.6f}")
print(f"Overall feature std: {X.std():.6f}")

zero_percentage = np.mean(X == 0) * 100

print(f"Zero feature values: {zero_percentage:.2f}%")


# --------------------------------------------------
# FEATURE STATISTICS
# --------------------------------------------------

feature_means = X.mean(axis=0)
feature_stds = X.std(axis=0)
feature_mins = X.min(axis=0)
feature_maxs = X.max(axis=0)

print("\n========== FEATURE STATISTICS ==========")

for i in range(min(126, X.shape[1])):
    print(
        f"{i:3d}: "
        f"min={feature_mins[i]: .4f}  "
        f"max={feature_maxs[i]: .4f}  "
        f"mean={feature_means[i]: .4f}  "
        f"std={feature_stds[i]: .4f}"
    )


# --------------------------------------------------
# MODEL FEATURE IMPORTANCE
# --------------------------------------------------

if hasattr(model, "feature_importances_"):

    importance = model.feature_importances_

    top_indices = np.argsort(importance)[::-1][:20]

    print("\n========== TOP 20 FEATURE IMPORTANCES ==========")

    for rank, index in enumerate(top_indices, 1):
        print(
            f"{rank:2d}. Feature {index:3d} "
            f"importance={importance[index]:.6f}"
        )


print("\n========== MODEL INSPECTION COMPLETE ==========")