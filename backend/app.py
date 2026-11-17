from pathlib import Path
import base64
import time
import traceback
from contextlib import asynccontextmanager

import cv2
import joblib
import mediapipe as mp
import numpy as np

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware


# ==========================================================
# PATHS / CONFIG
# ==========================================================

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
NUM_HANDS = 2


# ==========================================================
# GLOBAL MODELS
# ==========================================================

classifier = None
landmarker = None


# ==========================================================
# MODEL LOADING
# ==========================================================

def load_models():
    global classifier, landmarker

    print("\n========== LOADING SAMVAAD MODELS ==========")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Classifier not found: {MODEL_PATH}"
        )

    if not LANDMARKER_PATH.exists():
        raise FileNotFoundError(
            f"MediaPipe model not found: {LANDMARKER_PATH}"
        )

    classifier = joblib.load(MODEL_PATH)

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = (
        mp.tasks.vision.HandLandmarkerOptions
    )
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(LANDMARKER_PATH)
        ),
        running_mode=RunningMode.VIDEO,
        num_hands=NUM_HANDS,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    landmarker = HandLandmarker.create_from_options(
        options
    )

    print(
        "Classifier:",
        type(classifier).__name__
    )

    print(
        "Expected features:",
        classifier.n_features_in_
    )

    print(
        "Recognized letters:",
        list(classifier.classes_)
    )

    print(
        "MediaPipe hand landmarker: READY"
    )

    print(
        "========== MODELS LOADED ==========\n"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()

    yield

    global landmarker

    if landmarker is not None:
        landmarker.close()
        landmarker = None

    print("Samvaad backend stopped.")


# ==========================================================
# FASTAPI
# ==========================================================

app = FastAPI(
    title="Samvaad ISL Recognition API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "application": "Samvaad ISL Recognition",
        "status": "running",
        "model": "Random Forest - Hand Landmarks",
    }


@app.get("/health")
def health():
    return {
        "status": (
            "ready"
            if (
                classifier is not None
                and landmarker is not None
            )
            else "loading"
        ),
        "classifier_loaded": (
            classifier is not None
        ),
        "landmarker_loaded": (
            landmarker is not None
        ),
    }


# ==========================================================
# FRAME DECODING
# ==========================================================

def decode_frame(frame_data):
    """
    Decode base64 JPEG into OpenCV BGR image.
    """

    if not frame_data:
        raise ValueError(
            "Frame data is missing."
        )

    if "," in frame_data:
        frame_data = frame_data.split(
            ",",
            1
        )[1]

    image_bytes = base64.b64decode(
        frame_data
    )

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(
            "Could not decode webcam frame."
        )

    return image


# ==========================================================
# FEATURE EXTRACTION
# ==========================================================

def extract_features(
    image,
    detection_result
):
    """
    Creates the exact 126-feature vector
    used during training.

    63 features = left hand
    63 features = right hand
    """

    features = np.zeros(
        TOTAL_FEATURES,
        dtype=np.float32
    )

    detected_hand_count = 0

    if not detection_result.hand_landmarks:
        return (
            features,
            detected_hand_count
        )

    for index, hand_landmarks in enumerate(
        detection_result.hand_landmarks
    ):

        hand_name = None

        if (
            detection_result.handedness
            and index
            < len(
                detection_result.handedness
            )
        ):
            categories = (
                detection_result
                .handedness[index]
            )

            if categories:
                hand_name = (
                    categories[0]
                    .category_name
                    .lower()
                )

        if hand_name == "left":
            start = 0

        elif hand_name == "right":
            start = FEATURES_PER_HAND

        else:
            start = (
                index
                * FEATURES_PER_HAND
            )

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

        end = (
            start
            + FEATURES_PER_HAND
        )

        features[
            start:end
        ] = hand_features[:FEATURES_PER_HAND]

        detected_hand_count += 1

    return (
        features,
        detected_hand_count
    )


# ==========================================================
# PREDICTION
# ==========================================================

def predict_letter(features):

    feature_batch = (
        features.reshape(1, -1)
    )

    probabilities = (
        classifier
        .predict_proba(
            feature_batch
        )[0]
    )

    best_index = int(
        np.argmax(
            probabilities
        )
    )

    letter = str(
        classifier
        .classes_[best_index]
    )

    confidence = float(
        probabilities[
            best_index
        ]
    )

    top_indices = (
        np.argsort(
            probabilities
        )[::-1][:3]
    )

    top_predictions = []

    for index in top_indices:

        top_predictions.append({
            "letter": str(
                classifier
                .classes_[index]
            ),
            "confidence": float(
                probabilities[index]
            ),
        })

    return (
        letter,
        confidence,
        top_predictions
    )


# ==========================================================
# WEBSOCKET
# ==========================================================

@app.websocket(
    "/ws/isl-recognize"
)
async def recognize_websocket(
    websocket: WebSocket
):

    await websocket.accept()

    print(
        "========================================"
    )

    print(
        "WEBCAM CLIENT CONNECTED"
    )

    print(
        "========================================"
    )

    last_timestamp_ms = 0

    frame_count = 0

    prediction_count = 0

    try:

        await websocket.send_json({
            "type": "connection",
            "status": "connected",
            "message": (
                "Samvaad recognition "
                "backend connected."
            ),
        })

        while True:

            # --------------------------------------------------
            # RECEIVE FRAME
            # --------------------------------------------------

            message = (
                await websocket
                .receive_json()
            )

            if (
                message.get("type")
                != "frame"
            ):
                await websocket.send_json({
                    "type": "error",
                    "message": (
                        "Expected a webcam frame."
                    ),
                })

                continue

            frame_count += 1

            frame_start = (
                time.perf_counter()
            )

            try:

                frame_data = (
                    message.get(
                        "data"
                    )
                )

                if not frame_data:
                    raise ValueError(
                        "Frame data is missing."
                    )

                image = (
                    decode_frame(
                        frame_data
                    )
                )

                print(
                    f"Frame #{frame_count}: "
                    f"{image.shape[1]}x"
                    f"{image.shape[0]}"
                )

                # --------------------------------------------------
                # BGR -> RGB
                # --------------------------------------------------

                rgb_image = (
                    cv2.cvtColor(
                        image,
                        cv2.COLOR_BGR2RGB
                    )
                )

                mp_image = mp.Image(
                    image_format=(
                        mp.ImageFormat.SRGB
                    ),
                    data=rgb_image,
                )

                # --------------------------------------------------
                # MEDIA PIPE TIMESTAMP
                # --------------------------------------------------

                timestamp_ms = int(
                    time.monotonic()
                    * 1000
                )

                timestamp_ms = max(
                    timestamp_ms,
                    last_timestamp_ms
                    + 1
                )

                last_timestamp_ms = (
                    timestamp_ms
                )

                # --------------------------------------------------
                # LANDMARK DETECTION
                # --------------------------------------------------

                detection_result = (
                    landmarker
                    .detect_for_video(
                        mp_image,
                        timestamp_ms,
                    )
                )

                (
                    features,
                    detected_hand_count,
                ) = extract_features(
                    image,
                    detection_result
                )

                processing_ms = (
                    time.perf_counter()
                    - frame_start
                ) * 1000

                # ==================================================
                # NO HAND
                # ==================================================

                if (
                    detected_hand_count
                    == 0
                ):

                    await websocket.send_json({
                        "type": "prediction",
                        "detected": False,
                        "letter": None,
                        "confidence": 0.0,
                        "hands": [],
                        "top_predictions": [],
                        "processing_ms": round(
                            processing_ms,
                            2
                        ),
                    })

                    continue

                # ==================================================
                # PREDICTION
                # ==================================================

                (
                    letter,
                    confidence,
                    top_predictions,
                ) = predict_letter(
                    features
                )

                prediction_count += 1

                print(
                    f"Live prediction: "
                    f"{letter} "
                    f"({confidence:.2f}) | "
                    +
                    " | ".join(
                        f"{p['letter']}="
                        f"{p['confidence']:.2f}"
                        for p
                        in top_predictions
                    )
                )

                processing_ms = (
                    time.perf_counter()
                    - frame_start
                ) * 1000

                # ==================================================
                # IMPORTANT:
                #
                # DO NOT SEND ALL 21 LANDMARKS
                # OVER THE WEBSOCKET.
                #
                # Recognition only needs:
                # letter + confidence + top predictions.
                #
                # This dramatically reduces the message size
                # and removes the React landmark rendering
                # from the live recognition path.
                # ==================================================
                                  
                prediction_payload = {
                    "type": "prediction",

                    "detected": True,

                    "letter": letter,

                    "confidence": round(
                        confidence,
                        4
                    ),

                    "top_predictions":
                        top_predictions,

                    "hands": [],

                    "processing_ms":
                        round(
                            processing_ms,
                            2
                        ),
                }

                print(
                    "Sending prediction "
                    f"#{prediction_count} "
                    f"to browser..."
                )

                await websocket.send_json(
                    prediction_payload
                )

                print(
                    "Prediction sent successfully."
                )

            except Exception as error:

                print(
                    "----------------------------------------"
                )

                print(
                    "FRAME PROCESSING ERROR"
                )

                print(
                    repr(error)
                )

                traceback.print_exc()

                print(
                    "----------------------------------------"
                )

                try:

                    await websocket.send_json({
                        "type": "error",
                        "message": str(
                            error
                        ),
                    })

                except Exception as send_error:

                    print(
                        "Could not send error "
                        "to browser:",
                        repr(
                            send_error
                        )
                    )

                    break

    except WebSocketDisconnect as error:

        print(
            "========================================"
        )

        print(
            "BROWSER CLOSED WEBSOCKET"
        )

        print(
            f"WebSocketDisconnect code: "
            f"{getattr(error, 'code', 'unknown')}"
        )

        print(
            f"Frames received: "
            f"{frame_count}"
        )

        print(
            f"Predictions sent: "
            f"{prediction_count}"
        )

        print(
            "========================================"
        )

    except Exception as error:

        print(
            "========================================"
        )

        print(
            "WEBSOCKET SERVER ERROR"
        )

        print(
            repr(error)
        )

        traceback.print_exc()

        print(
            "========================================"
        )

        try:
            await websocket.close()
        except Exception:
            pass