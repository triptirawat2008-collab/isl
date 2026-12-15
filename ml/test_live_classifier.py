from pathlib import Path
import cv2
import joblib
import mediapipe as mp
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT_DIR
    / "ml"
    / "models"
    / "random_forest_landmarks_optimized.joblib"
)

LANDMARKER_PATH = (
    ROOT_DIR
    / "ml"
    / "models"
    / "mediapipe"
    / "hand_landmarker.task"
)

FEATURES_PER_HAND = 63
TOTAL_FEATURES = 126


print("\n========================================")
print(" SAMVAAD - DIRECT LIVE CLASSIFIER TEST")
print("========================================")

print("Loading model...")
classifier = joblib.load(MODEL_PATH)

print("Model:", type(classifier).__name__)
print("Features:", classifier.n_features_in_)
print("Classes:", classifier.classes_)

print("\nLoading MediaPipe hand landmarker...")

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(LANDMARKER_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

landmarker = HandLandmarker.create_from_options(options)

print("MediaPipe ready.")
print("\nOpening webcam...")
print("Press Q to quit.\n")


def extract_features(detection_result):
    features = np.zeros(TOTAL_FEATURES, dtype=np.float32)

    if not detection_result.hand_landmarks:
        return features, 0

    detected_count = 0

    for index, hand_landmarks in enumerate(
        detection_result.hand_landmarks
    ):
        hand_name = None

        if (
            detection_result.handedness
            and index < len(detection_result.handedness)
        ):
            categories = detection_result.handedness[index]

            if categories:
                hand_name = categories[0].category_name.lower()

        if hand_name == "left":
            start = 0
        elif hand_name == "right":
            start = FEATURES_PER_HAND
        else:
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
            dtype=np.float32,
        )

        end = start + FEATURES_PER_HAND

        features[start:end] = (
            hand_features[:FEATURES_PER_HAND]
        )

        detected_count += 1

    return features, detected_count


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    landmarker.close()
    raise SystemExit(1)


frame_timestamp_ms = 0
last_prediction = None

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("ERROR: Could not read webcam frame.")
            break

        frame_timestamp_ms += 33

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        result = landmarker.detect_for_video(
            mp_image,
            frame_timestamp_ms,
        )

        features, hand_count = extract_features(result)

        display = frame.copy()

        if hand_count == 0:
            text = "No hand detected"
            cv2.putText(
                display,
                text,
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )

        else:
            probabilities = classifier.predict_proba(
                features.reshape(1, -1)
            )[0]

            best_index = int(
                np.argmax(probabilities)
            )

            letter = str(
                classifier.classes_[best_index]
            )

            confidence = float(
                probabilities[best_index]
            )

            top_indices = (
                np.argsort(probabilities)[::-1][:3]
            )

            top = " | ".join(
                f"{classifier.classes_[i]}={probabilities[i]:.2f}"
                for i in top_indices
            )

            if (
                last_prediction !=
                (letter, round(confidence, 3))
            ):
                print(
                    f"Live prediction: "
                    f"{letter} ({confidence:.2f}) | "
                    f"{top} | "
                    f"hands={hand_count}"
                )

                print(
                    f"Feature stats: "
                    f"min={features.min():.4f}, "
                    f"max={features.max():.4f}, "
                    f"mean={features.mean():.4f}, "
                    f"std={features.std():.4f}, "
                    f"zeros={np.count_nonzero(features == 0)}"
                )

                print(
                    "Left hand wrist:",
                    features[0:3]
                )

                print(
                    "Right hand wrist:",
                    features[63:66]
                )

                last_prediction = (
                    letter,
                    round(confidence, 3)
                )

            cv2.putText(
                display,
                f"{letter}  {confidence:.2f}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0),
                3,
            )

            cv2.putText(
                display,
                top,
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                display,
                f"Hands: {hand_count}",
                (30, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        cv2.imshow(
            "Samvaad - Direct Live Classifier Test",
            display,
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()

print("\n========================================")
print(" DIRECT LIVE TEST COMPLETE")
print("========================================")