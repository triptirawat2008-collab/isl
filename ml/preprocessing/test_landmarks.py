from mediapipe.tasks.python.vision import drawing_utils
import cv2
import mediapipe as mp
from pathlib import Path

# Dataset image
image_path = Path(
    "datasets/alphabet/Dataset/Training/A/0.jpg"
)

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(f"Could not load: {image_path}")

# MediaPipe model
model_path = "ml/models/mediapipe/hand_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5
)

# Convert image to MediaPipe format
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb_image
)

# Detect hand landmarks
with HandLandmarker.create_from_options(options) as landmarker:

    result = landmarker.detect(mp_image)

  
if result.hand_landmarks:
    print("\nHAND(S) DETECTED!")

    print("Number of hands detected:", len(result.hand_landmarks))

    height, width, _ = image.shape

    for hand_index, landmarks in enumerate(result.hand_landmarks):

        print(
            f"Hand {hand_index + 1}: "
            f"{len(landmarks)} landmarks"
        )

        for landmark in landmarks:
            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(
                image,
                (x, y),
                5,
                (0, 255, 0),
                -1
            )

    output_path = "ml/evaluation/landmark_test_result.jpg"
    cv2.imwrite(output_path, image)

    print("Annotated image saved:", output_path)

else:
    print("\nNO HAND DETECTED.")
