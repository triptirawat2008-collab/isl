from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
import time


# ============================================================
# SAMVAAD - LANDMARK FEATURE EXTRACTION
# ============================================================

BASE = Path("datasets/alphabet/Dataset")
OUTPUT = Path("ml/features")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Generate all three datasets using the SAME extractor.
SPLITS = ["Training", "Validation", "Testing"]

MODEL_PATH = "ml/models/mediapipe/hand_landmarker.task"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

FEATURES_PER_HAND = 63
TOTAL_FEATURES = 126


# ============================================================
# MEDIAPIPE SETUP
# ============================================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
)


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(image, landmarker):
    """
    Extract exactly 126 features.

    Slot 0:
        Left hand -> 63 features

    Slot 1:
        Right hand -> 63 features

    Missing hand:
        All 63 features remain zero.
    """

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    result = landmarker.detect(mp_image)

    features = np.zeros(
        TOTAL_FEATURES,
        dtype=np.float32
    )

    if not result.hand_landmarks:
        return features, False

    hand_found = False

    for index, hand_landmarks in enumerate(
        result.hand_landmarks
    ):
        hand_name = None

        if (
            result.handedness
            and index < len(result.handedness)
        ):
            categories = result.handedness[index]

            if categories:
                hand_name = (
                    categories[0]
                    .category_name
                    .lower()
                )

        # IMPORTANT:
        # Use the same handedness -> feature-slot mapping
        # used by the live backend.
        if hand_name == "left":
            start = 0

        elif hand_name == "right":
            start = FEATURES_PER_HAND

        else:
            # Fallback only if handedness is unavailable.
            start = index * FEATURES_PER_HAND

        coordinates = []

        for landmark in hand_landmarks:
            coordinates.extend([
                landmark.x,
                landmark.y,
                landmark.z,
            ])

        hand_features = np.asarray(
            coordinates,
            dtype=np.float32
        )

        end = start + FEATURES_PER_HAND

        features[start:end] = (
            hand_features[:FEATURES_PER_HAND]
        )

        hand_found = True

    return features, hand_found


# ============================================================
# PROCESS DATASET SPLIT
# ============================================================

def process_split(split_name, landmarker):

    print(f"\n{'=' * 50}")
    print(f"PROCESSING {split_name.upper()}")
    print(f"{'=' * 50}")

    split_path = BASE / split_name

    if not split_path.exists():
        print("WARNING: Split does not exist:", split_path)
        return

    classes = sorted([
        folder
        for folder in split_path.iterdir()
        if folder.is_dir()
    ])

    total_images = sum(
        1
        for folder in classes
        for file in folder.iterdir()
        if file.suffix.lower()
        in IMAGE_EXTENSIONS
    )

    print("Classes:", len(classes))
    print("Images:", total_images)

    X = []
    y = []
    paths = []
    failed = []

    processed = 0
    detected = 0

    start_time = time.time()

    for class_folder in classes:

        label = class_folder.name

        image_files = sorted([
            file
            for file in class_folder.iterdir()
            if file.suffix.lower()
            in IMAGE_EXTENSIONS
        ])

        print(
            f"\nProcessing {label} "
            f"({len(image_files)} images)"
        )

        for image_file in image_files:

            image = cv2.imread(
                str(image_file)
            )

            if image is None:
                failed.append(
                    str(image_file)
                )

                processed += 1
                continue

            try:

                features, hand_found = (
                    extract_features(
                        image,
                        landmarker
                    )
                )

                if hand_found:

                    X.append(features)
                    y.append(label)
                    paths.append(
                        str(image_file)
                    )

                    detected += 1

                else:

                    failed.append(
                        str(image_file)
                    )

            except Exception as error:

                print(
                    "ERROR:",
                    image_file,
                    error
                )

                failed.append(
                    str(image_file)
                )

            processed += 1

            if processed % 250 == 0:

                elapsed = (
                    time.time() - start_time
                )

                print(
                    f"Progress: "
                    f"{processed}/{total_images} | "
                    f"Hands detected: {detected} | "
                    f"Failed: {len(failed)} | "
                    f"Time: {elapsed:.1f}s",
                    flush=True
                )

    # ========================================================
    # SAVE FEATURES
    # ========================================================

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(y)

    paths = np.asarray(paths)

    output_file = (
        OUTPUT
        / f"{split_name.lower()}_landmarks.npz"
    )

    np.savez_compressed(
        output_file,
        X=X,
        y=y,
        paths=paths
    )

    failed_file = (
        OUTPUT
        / f"{split_name.lower()}_landmark_failures.txt"
    )

    with open(
        failed_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(failed)
        )

    elapsed = (
        time.time() - start_time
    )

    print(
        f"\n{'=' * 50}"
    )
    print(
        f"{split_name.upper()} SUMMARY"
    )
    print(
        f"{'=' * 50}"
    )

    print(
        "Total images:",
        total_images
    )

    print(
        "Successfully detected:",
        detected
    )

    print(
        "Failed/no hand:",
        len(failed)
    )

    print(
        "Feature shape:",
        X.shape
    )

    print(
        "Label shape:",
        y.shape
    )

    if len(X) > 0:

        zero_counts = np.sum(
            X == 0,
            axis=1
        )

        print(
            "Min:",
            float(X.min())
        )

        print(
            "Max:",
            float(X.max())
        )

        print(
            "Mean:",
            float(X.mean())
        )

        print(
            "Std:",
            float(X.std())
        )

        print(
            "Avg zeros/sample:",
            float(zero_counts.mean())
        )

        print(
            "Samples with 63 zeros:",
            int(np.sum(
                zero_counts == 63
            ))
        )

    print(
        "Time:",
        round(elapsed, 2),
        "seconds"
    )

    print(
        "Saved:",
        output_file
    )

    print(
        "Failure list:",
        failed_file
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\n")
    print("=" * 60)
    print(" SAMVAAD - LANDMARK FEATURE EXTRACTION")
    print("=" * 60)
    print(
        "Feature format:",
        TOTAL_FEATURES,
        "features"
    )
    print(
        "Left hand:",
        "features 0-62"
    )
    print(
        "Right hand:",
        "features 63-125"
    )
    print("=" * 60)

    with HandLandmarker.create_from_options(
        options
    ) as landmarker:

        for split in SPLITS:

            process_split(
                split,
                landmarker
            )

    print("\n")
    print("=" * 60)
    print(" ALL LANDMARK EXTRACTION COMPLETED!")
    print("=" * 60)