import {
  useEffect,
  useRef,
  useState,
} from 'react';

import {
  FilesetResolver,
  HandLandmarker,
} from '@mediapipe/tasks-vision';

const WASM_PATH =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm';

const MODEL_PATH =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

export function useHandLandmarks({
  videoRef,
  enabled,
  isCameraActive,
}) {
  const [landmarks, setLandmarks] =
    useState([]);

  const landmarkerRef =
    useRef(null);

  const animationFrameRef =
    useRef(null);

  const runningRef =
    useRef(false);

  const lastVideoTimeRef =
    useRef(-1);

  /*
   * ---------------------------------------------------------
   * INITIALIZE MEDIAPIPE HAND LANDMARKER
   * ---------------------------------------------------------
   *
   * This is completely separate from the recognition
   * WebSocket and backend.
   */
  useEffect(() => {
    let cancelled = false;

    const createLandmarker =
      async () => {
        try {
          console.log(
            '========== INITIALIZING FRONTEND HAND LANDMARKER =========='
          );

          const vision =
            await FilesetResolver.forVisionTasks(
              WASM_PATH
            );

          let landmarker = null;

          /*
           * Try GPU first.
           */
          try {
            landmarker =
              await HandLandmarker.createFromOptions(
                vision,
                {
                  baseOptions: {
                    modelAssetPath:
                      MODEL_PATH,
                    delegate: 'GPU',
                  },

                  runningMode: 'VIDEO',

                  numHands: 2,

                  minHandDetectionConfidence:
                    0.5,

                  minHandPresenceConfidence:
                    0.5,

                  minTrackingConfidence:
                    0.5,
                }
              );
          } catch (gpuError) {
            console.warn(
              'GPU hand landmarker initialization failed. Falling back to CPU.',
              gpuError
            );

            /*
             * CPU fallback.
             */
            landmarker =
              await HandLandmarker.createFromOptions(
                vision,
                {
                  baseOptions: {
                    modelAssetPath:
                      MODEL_PATH,
                    delegate: 'CPU',
                  },

                  runningMode: 'VIDEO',

                  numHands: 2,

                  minHandDetectionConfidence:
                    0.5,

                  minHandPresenceConfidence:
                    0.5,

                  minTrackingConfidence:
                    0.5,
                }
              );
          }

          if (cancelled) {
            try {
              landmarker.close();
            } catch {
              // Ignore cleanup error.
            }

            return;
          }

          landmarkerRef.current =
            landmarker;

          console.log(
            'Frontend hand landmark detector ready'
          );
        } catch (error) {
          console.error(
            'Could not initialize frontend hand landmark detector:',
            error
          );
        }
      };

    createLandmarker();

    return () => {
      cancelled = true;

      if (
        landmarkerRef.current
      ) {
        try {
          landmarkerRef.current.close();
        } catch (error) {
          console.warn(
            'Error closing hand landmarker:',
            error
          );
        }

        landmarkerRef.current =
          null;
      }
    };
  }, []);

  /*
   * ---------------------------------------------------------
   * DETECTION LOOP
   * ---------------------------------------------------------
   *
   * Runs ONLY when:
   *
   *   enabled === true
   *   isCameraActive === true
   *
   * It never connects to or disconnects from the
   * recognition backend.
   */
  useEffect(() => {
    /*
     * Hand landmark visualization OFF.
     */
    if (
      !enabled ||
      !isCameraActive
    ) {
      runningRef.current =
        false;

      lastVideoTimeRef.current =
        -1;

      setLandmarks([]);

      if (
        animationFrameRef.current
      ) {
        cancelAnimationFrame(
          animationFrameRef.current
        );

        animationFrameRef.current =
          null;
      }

      return undefined;
    }

    runningRef.current =
      true;

    const detect = () => {
      if (
        !runningRef.current
      ) {
        return;
      }

      const video =
        videoRef?.current;

      const landmarker =
        landmarkerRef.current;

      /*
       * Wait for both MediaPipe and
       * webcam video to be ready.
       */
      if (
        !video ||
        !landmarker ||
        video.readyState <
          HTMLMediaElement.HAVE_CURRENT_DATA ||
        !video.videoWidth ||
        !video.videoHeight
      ) {
        animationFrameRef.current =
          requestAnimationFrame(
            detect
          );

        return;
      }

      /*
       * Only process a new video frame.
       */
      if (
        video.currentTime !==
        lastVideoTimeRef.current
      ) {
        lastVideoTimeRef.current =
          video.currentTime;

        try {
          const result =
            landmarker.detectForVideo(
              video,
              performance.now()
            );

          const detectedHands =
            result?.landmarks ||
            [];

          const handedness =
            result?.handednesses ||
            [];

          const safeHands =
            detectedHands.map(
              (
                points,
                handIndex
              ) => ({
                landmarks:
                  points.map(
                    (point) => ({
                      x:
                        Number(
                          point?.x
                        ) || 0,

                      y:
                        Number(
                          point?.y
                        ) || 0,

                      z:
                        Number(
                          point?.z
                        ) || 0,
                    })
                  ),

                handedness:
                  handedness[
                    handIndex
                  ]?.[0]
                    ?.categoryName ||
                  '',
              })
            );

          setLandmarks(
            safeHands
          );
        } catch (error) {
          console.error(
            'Hand landmark detection error:',
            error
          );
        }
      }

      animationFrameRef.current =
        requestAnimationFrame(
          detect
        );
    };

    animationFrameRef.current =
      requestAnimationFrame(
        detect
      );

    return () => {
      runningRef.current =
        false;

      lastVideoTimeRef.current =
        -1;

      if (
        animationFrameRef.current
      ) {
        cancelAnimationFrame(
          animationFrameRef.current
        );

        animationFrameRef.current =
          null;
      }
    };
  }, [
    enabled,
    isCameraActive,
    videoRef,
  ]);

  return {
    landmarks,
  };
}