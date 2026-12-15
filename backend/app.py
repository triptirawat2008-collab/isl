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
    / "landmarks"
    / "random_forest.joblib"
)

NORMALIZED_MODEL_PATH = (
    ROOT_DIR
    / "ml"
    / "experiments"
    / "random_forest_normalized.joblib"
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
# AUTOMATIC SIGN CAPTURE SETTINGS
# ==========================================================

SIGN_STABILITY_SECONDS = 0.40
LANDMARK_STABILITY_THRESHOLD = 0.012
LANDMARK_REARM_THRESHOLD = 0.035
REARM_MOVEMENT_FRAMES = 2
MIN_CAPTURE_CONFIDENCE = 0.0
# ==========================================================
# GLOBAL MODELS
# ==========================================================

classifier = None
normalized_classifier = None
landmarker = None


# ==========================================================
# MODEL LOADING
# ==========================================================

def load_models():
    global classifier, normalized_classifier, landmarker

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

    if not NORMALIZED_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Normalized experimental model not found: "
            f"{NORMALIZED_MODEL_PATH}"
        )

    normalized_classifier = joblib.load(
        NORMALIZED_MODEL_PATH
    )

    print(
        "Normalized experimental classifier:",
        type(normalized_classifier).__name__
    )

    print(
        "Normalized model features:",
        normalized_classifier.n_features_in_
    )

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
# LIVE LANDMARK NORMALIZATION
# ==========================================================

def normalize_live_features(features, image_shape):
    """
    Applies exactly the same normalization used
    by compare_normalized_landmarks.py.
    """

    result = features.reshape(2, 21, 3).copy()

    height, width = image_shape[:2]
    aspect = width / height

    active = []

    for hand in result:
        if np.any(hand[:, :2] != 0):
            hand[:, 0] *= aspect
            hand[:, 2] *= aspect
            active.append(hand)

    if not active:
        return features.copy()

    all_points = np.concatenate(active, axis=0)

    min_x = all_points[:, 0].min()
    max_x = all_points[:, 0].max()
    min_y = all_points[:, 1].min()
    max_y = all_points[:, 1].max()

    scale = max(
        max_x - min_x,
        max_y - min_y
    )

    if scale < 1e-8:
        return features.copy()

    for hand in result:
        if np.any(hand[:, :2] != 0):
            hand[:, 0] = (hand[:, 0] - min_x) / scale
            hand[:, 1] = (hand[:, 1] - min_y) / scale
            hand[:, 2] /= scale

    return result.reshape(126).astype(np.float32)


# ==========================================================
# PREDICTION
# ==========================================================

def predict_letter(features, selected_classifier=None):

    if selected_classifier is None:
        selected_classifier = classifier

    feature_batch = (
        features.reshape(1, -1)
    )

    probabilities = (
        selected_classifier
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
        selected_classifier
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
                selected_classifier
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
# ==========================================================
# AUTOMATIC SIGN STABILITY DETECTOR
# ==========================================================

def update_auto_capture(
    state,
    features,
    detected_hand_count,
    letter,
    confidence
):
    now = time.monotonic()

    # No hands: release and re-arm recognition.
    if detected_hand_count == 0:
        state["previous_features"] = None
        state["previous_slots"] = ()
        state["candidate_letter"] = None
        state["stable_since"] = None
        state["committed_features"] = None
        state["committed_slots"] = ()
        state["armed"] = True
        return False

    # Identify occupied hand slots.
    active_slots = tuple(
        index
        for index in range(NUM_HANDS)
        if np.linalg.norm(
            features[
                index * FEATURES_PER_HAND:
                (index + 1) * FEATURES_PER_HAND
            ]
        ) > 1e-6
    )

    # Calculate movement between consecutive frames.
    previous = state["previous_features"]
    previous_slots = state["previous_slots"]

    motion = None

    if previous is not None and active_slots == previous_slots:
        current_values = np.concatenate([
            features[
                i * FEATURES_PER_HAND:
                (i + 1) * FEATURES_PER_HAND
            ]
            for i in active_slots
        ])

        previous_values = np.concatenate([
            previous[
                i * FEATURES_PER_HAND:
                (i + 1) * FEATURES_PER_HAND
            ]
            for i in active_slots
        ])

        motion = float(np.mean(np.abs(
            current_values - previous_values
        )))

    state["previous_features"] = features.copy()
    state["previous_slots"] = active_slots

    # Re-arm only after a meaningful change from the
    # previously committed hand position.
    if not state["armed"]:
        committed = state["committed_features"]
        committed_slots = state["committed_slots"]

        if committed is None or active_slots != committed_slots:
            state["armed"] = True
        else:
            current_values = np.concatenate([
                features[
                    i * FEATURES_PER_HAND:
                    (i + 1) * FEATURES_PER_HAND
                ]
                for i in active_slots
            ])

            committed_values = np.concatenate([
                committed[
                    i * FEATURES_PER_HAND:
                    (i + 1) * FEATURES_PER_HAND
                ]
                for i in active_slots
            ])

            displacement = float(np.mean(np.abs(
                current_values - committed_values
            )))

            if displacement >= LANDMARK_REARM_THRESHOLD:
                state["armed"] = True

        if not state["armed"]:
            return False

        state["candidate_letter"] = None
        state["stable_since"] = None

    # Reject missing or low-confidence predictions.
    if (
        not letter
        or confidence < MIN_CAPTURE_CONFIDENCE
    ):
        state["candidate_letter"] = None
        state["stable_since"] = None
        return False

    # Start or reset the stability timer.
    if (
        state["candidate_letter"] != letter
        or motion is None
        or motion > LANDMARK_STABILITY_THRESHOLD
    ):
        state["candidate_letter"] = letter
        state["stable_since"] = now
        return False

    if state["stable_since"] is None:
        state["stable_since"] = now
        return False

    # Commit this sign exactly once.
    if now - state["stable_since"] >= SIGN_STABILITY_SECONDS:
        state["armed"] = False
        state["committed_features"] = features.copy()
        state["committed_slots"] = active_slots

        print(
            f"AUTO CAPTURE: {letter} "
            f"({confidence:.2f})"
        )

        return True

    return False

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

    # Automatic capture state for this WebSocket session.
    capture_state = {
        "previous_features": None,
        "previous_slots": (),
        "candidate_letter": None,
        "stable_since": None,
        "committed_features": None,
        "committed_slots": (),
        "armed": True,
    }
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
                # TEMPORARY DEBUG: SAVE LIVE FRAME
                debug_frame_path = ROOT_DIR / "debug_live_frame.jpg"
                cv2.imwrite(
                    str(debug_frame_path),
                    image
                )
                print(
                    "DEBUG FRAME SAVED:",
                    debug_frame_path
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

                # TEMPORARY DEBUG: CHECK HAND DETECTION
                print(
                    "Detected hands:",
                    len(detection_result.hand_landmarks)
                )

                for i, categories in enumerate(
                    detection_result.handedness
                ):
                    if categories:
                        print(
                            f"Hand {i}: "
                            f"{categories[0].category_name} | "
                            f"Score: {categories[0].score:.3f}"
                        )
                (
                    features,
                    detected_hand_count,
                ) = extract_features(
                    image,
                    detection_result
                )
                # TEMPORARY DEBUG: FEATURE SLOT CHECK
                print(
                    "Left-hand slot (0-62):",
                    np.count_nonzero(features[:63]),
                    "non-zero values"
                )

                print(
                    "Right-hand slot (63-125):",
                    np.count_nonzero(features[63:]),
                    "non-zero values"
                )

                print(
                    "Left slot norm:",
                    round(float(np.linalg.norm(features[:63])), 4)
                )

                print(
                    "Right slot norm:",
                    round(float(np.linalg.norm(features[63:])), 4)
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
                    update_auto_capture(
                        capture_state,
                        features,
                        0,
                        None,
                        0.0
                    )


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

                # EXPERIMENTAL NORMALIZED MODEL
                normalized_features = normalize_live_features(
                    features,
                    image.shape
                )

                # ONE-TIME LIVE FEATURE CAPTURE
                debug_features_path = (
                    ROOT_DIR / "debug_live_features.npz"
                )
                debug_frame_path = (
                    ROOT_DIR / "debug_live_capture.jpg"
                )

                if not debug_features_path.exists():
                    image_saved = cv2.imwrite(
                        str(debug_frame_path),
                        image
                    )

                    np.savez_compressed(
                        debug_features_path,
                        raw_features=features.copy(),
                        normalized_features=normalized_features.copy(),
                        image_height=image.shape[0],
                        image_width=image.shape[1],
                        detected_hand_count=detected_hand_count,
                        capture_image_saved=image_saved,
                    )

                    print(
                        "LIVE FEATURES SAVED:",
                        debug_features_path
                    )
                    print(
                        "MATCHING FRAME SAVED:",
                        debug_frame_path,
                        "| Success:",
                        image_saved
                    )

                (
                    normalized_letter,
                    normalized_confidence,
                    normalized_top_predictions,
                ) = predict_letter(
                    normalized_features,
                    normalized_classifier
                )

                committed = update_auto_capture(
                    capture_state,
                    features,
                    detected_hand_count,
                    normalized_letter,
                    normalized_confidence
                )


                print(
                    f"NORMALIZED MODEL: "
                    f"{normalized_letter} "
                    f"({normalized_confidence:.2f}) | "
                    +
                    " | ".join(
                        f"{p['letter']}="
                        f"{p['confidence']:.2f}"
                        for p in normalized_top_predictions
                    )
                )

                print(
                    f"MODEL COMPARISON: "
                    f"Original={letter} ({confidence:.2f}) | "
                    f"Normalized={normalized_letter} "
                    f"({normalized_confidence:.2f})"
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
                    "committed": committed,

                    "letter": normalized_letter,

                    "confidence": round(
                        normalized_confidence,
                        4
                    ),

                    "top_predictions":
                        normalized_top_predictions,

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



