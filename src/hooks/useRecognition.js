import {
  useState,
  useEffect,
  useCallback,
  useRef,
} from 'react';

import mlService from '../services/mlService';

export function useRecognition({
  isCameraActive,
  videoRef,
}) {
  const [isRecognizing, setIsRecognizing] = useState(false);

  const [backendStatus, setBackendStatus] =
    useState('disconnected');

  const [backendError, setBackendError] =
    useState(null);

  const [currentSign, setCurrentSign] =
    useState(null);

  const [translationText, setTranslationText] =
    useState('');

  const [history, setHistory] =
    useState([]);

  const [copyFeedback, setCopyFeedback] =
    useState(false);

  const [isSimulationMode, setIsSimulationMode] =
    useState(false);

  const mountedRef = useRef(true);

  const captureIntervalRef = useRef(null);

  const videoElementRef = useRef(null);

  const canvasRef = useRef(null);

  const inFlightRef = useRef(false);

  const recognitionSessionRef = useRef(0);

  const stableLetterRef = useRef('');

  const stableCountRef = useRef(0);

  const lastCommittedRef = useRef('');

  const copyTimeoutRef = useRef(null);

  /*
   * Keep the latest camera state in refs.
   * This prevents the WebSocket/prediction listener from
   * needing to be recreated when React state changes.
   */
  const cameraActiveRef =
    useRef(isCameraActive);

  const recognizingRef =
    useRef(isRecognizing);

  useEffect(() => {
    cameraActiveRef.current =
      isCameraActive;
  }, [isCameraActive]);

  useEffect(() => {
    recognizingRef.current =
      isRecognizing;
  }, [isRecognizing]);

  /*
   * Store video element.
   */
  useEffect(() => {
    videoElementRef.current =
      videoRef?.current || null;
  }, [videoRef]);

  /*
   * Keep video ref updated.
   */
  useEffect(() => {
    const interval = setInterval(() => {
      if (
        videoRef?.current &&
        videoElementRef.current !== videoRef.current
      ) {
        videoElementRef.current =
          videoRef.current;
      }
    }, 250);

    return () => {
      clearInterval(interval);
    };
  }, [videoRef]);

  /*
   * Mount / unmount diagnostic.
   */
  useEffect(() => {
    mountedRef.current = true;

    console.log(
      '========== useRecognition MOUNT =========='
    );

    return () => {
      console.log(
        '========== useRecognition UNMOUNT =========='
      );

      mountedRef.current = false;

      if (captureIntervalRef.current) {
        clearInterval(
          captureIntervalRef.current
        );

        captureIntervalRef.current = null;
      }

      if (copyTimeoutRef.current) {
        clearTimeout(
          copyTimeoutRef.current
        );

        copyTimeoutRef.current = null;
      }
    };
  }, []);

  /*
   * Subscribe to MLService ONCE.
   *
   * This effect intentionally has no React recognition
   * state dependencies.
   */
  useEffect(() => {
    console.log(
      '========== MLService SUBSCRIBE =========='
    );

    const unsubscribe =
      mlService.subscribe((event, data) => {
        if (!mountedRef.current) {
          console.warn(
            'MLService event received after unmount:',
            event
          );

          return;
        }

        /*
         * -----------------------------
         * CONNECTION STATUS
         * -----------------------------
         */
        if (event === 'statusChange') {
          console.log(
            'ML backend status:',
            data
          );

          setBackendStatus(data);

          if (
            data !== 'connected'
          ) {
            inFlightRef.current = false;
          }

          return;
        }

        /*
         * -----------------------------
         * BACKEND ERROR
         * -----------------------------
         */
        if (event === 'backendError') {
          console.error(
            'ML backend error:',
            data
          );

          inFlightRef.current = false;

          setBackendError(
            data?.message ||
            data?.error ||
            'Backend error'
          );

          return;
        }

        /*
         * -----------------------------
         * PREDICTION
         * -----------------------------
         */
        if (event === 'prediction') {
          /*
           * VERY IMPORTANT:
           *
           * Receiving a prediction does NOT:
           * - disconnect WebSocket
           * - change backend status
           * - recreate capture interval
           * - reconnect socket
           */
          inFlightRef.current = false;

          const message =
            data || {};

          const rawLetter =
            message.letter ??
            message.prediction ??
            message.sign ??
            '';

          const letter =
            String(rawLetter)
              .trim()
              .toUpperCase();

          const rawConfidence =
            Number(
              message.confidence ??
              message.score ??
              0
            );

          const confidence =
            Number.isFinite(
              rawConfidence
            )
              ? rawConfidence
              : 0;

          const rawHands =
            Array.isArray(
              message.hands
            )
              ? message.hands
              : [];

          const safeHands =
            rawHands
              .map((hand) => {
                if (!hand) {
                  return null;
                }

                const landmarks =
                  Array.isArray(
                    hand.landmarks
                  )
                    ? hand.landmarks
                    : [];

                return {
                  ...hand,
                  landmarks:
                    landmarks
                      .filter(Boolean)
                      .map((point) => ({
                        x:
                          Number(point?.x) || 0,

                        y:
                          Number(point?.y) || 0,

                        z:
                          Number(point?.z) || 0,
                      })),
                };
              })
              .filter(Boolean);

          const rawTopPredictions =
            Array.isArray(
              message.top_predictions
            )
              ? message.top_predictions
            : [];

          const safeTopPredictions =
            rawTopPredictions
              .slice(0, 5)
              .map((item) => ({
                letter:
                  String(
                    item?.letter ??
                    item?.label ??
                    ''
                  ).toUpperCase(),

                confidence:
                  Number(
                    item?.confidence ??
                    item?.score ??
                    0
                  ) || 0,
              }));

          const processingMs =
            Number(
              message.processing_ms ??
              message.processingMs ??
              0
            );

          console.log(
            '========================================'
          );

          console.log(
            'PREDICTION RECEIVED'
          );

          console.log(
            'letter:',
            letter
          );

          console.log(
            'confidence:',
            confidence
          );

          console.log(
            'hands:',
            safeHands.length
          );

          console.log(
            'backend status:',
            mlService.status
          );

          console.log(
            'recognizing:',
            recognizingRef.current
          );

          console.log(
            '========================================'
          );

          /*
           * If backend says no usable sign,
           * keep the socket alive and clear only
           * the visual prediction.
           */
          if (!letter) {
            setCurrentSign(null);

            stableLetterRef.current =
              '';

            stableCountRef.current =
              0;

            return;
          }

          const nextSign = {
            text: letter,

            confidence,

            timestamp:
              new Date()
                .toLocaleTimeString(),

            hands: safeHands,

            processingMs:
              Number.isFinite(
                processingMs
              )
                ? processingMs
                : 0,

            topPredictions:
              safeTopPredictions,
          };

          /*
           * This React update must NOT cause
           * the WebSocket to be recreated.
           */
          setCurrentSign(
            nextSign
          );

          /*
           * -----------------------------
           * STABILITY FILTER
           * -----------------------------
           */

          if (
            stableLetterRef.current ===
            letter
          ) {
            stableCountRef.current += 1;
          } else {
            stableLetterRef.current =
              letter;

            stableCountRef.current =
              1;
          }

          /*
           * Require 4 consecutive
           * predictions before committing.
           */
          if (
            stableCountRef.current >= 4 &&
            lastCommittedRef.current !==
              letter
          ) {
            lastCommittedRef.current =
              letter;

            setTranslationText(
              (previous) =>
                `${previous}${letter}`
            );

            setHistory(
              (previous) => [
                ...previous,
                {
                  text: letter,
                  confidence,
                  timestamp:
                    new Date()
                      .toLocaleTimeString(),
                },
              ]
            );

            console.log(
              `Committed letter: ${letter}`
            );
          }

          console.log(
            `Live prediction: ${letter} (${confidence.toFixed(2)})`
          );

          return;
        }

        /*
         * -----------------------------
         * CONNECTION MESSAGE
         * -----------------------------
         */
        if (event === 'connection') {
          console.log(
            'Backend connection message:',
            data
          );

          return;
        }

        /*
         * -----------------------------
         * DISCONNECTED
         * -----------------------------
         */
        if (
          event === 'disconnected'
        ) {
          inFlightRef.current =
            false;

          console.warn(
            'WebSocket disconnected:',
            data
          );

          return;
        }
      });

    return () => {
      console.log(
        '========== MLService UNSUBSCRIBE =========='
      );

      unsubscribe();
    };
  }, []);

  /*
   * -----------------------------
   * CAPTURE LOOP
   * -----------------------------
   *
   * IMPORTANT:
   *
   * This effect depends only on:
   * - recognition state
   * - camera state
   * - backend connection
   *
   * currentSign is NOT a dependency.
   *
   * Therefore:
   *
   * prediction
   * -> setCurrentSign()
   * -> React render
   *
   * does NOT recreate the capture loop.
   */
  useEffect(() => {
    console.log(
      'Recognition capture effect:',
      {
        isRecognizing,
        isCameraActive,
        backendStatus,
      }
    );

    if (captureIntervalRef.current) {
      clearInterval(
        captureIntervalRef.current
      );

      captureIntervalRef.current =
        null;
    }

    if (
      !isRecognizing ||
      !isCameraActive ||
      backendStatus !== 'connected'
    ) {
      inFlightRef.current = false;

      return undefined;
    }

    if (
      !videoElementRef.current &&
      videoRef?.current
    ) {
      videoElementRef.current =
        videoRef.current;
    }

    const video =
      videoElementRef.current;

    if (!video) {
      console.warn(
        'Recognition: video element unavailable'
      );

      return undefined;
    }

    /*
     * Create canvas once.
     */
    if (!canvasRef.current) {
      canvasRef.current =
        document.createElement(
          'canvas'
        );
    }

    const canvas =
      canvasRef.current;

    canvas.width = 640;
    canvas.height = 360;

    const ctx =
      canvas.getContext(
        '2d',
        {
          willReadFrequently:
            false,
        }
      );

    if (!ctx) {
      console.error(
        'Could not create canvas context'
      );

      return undefined;
    }

    const captureFrame =
      async () => {
        if (
          !mountedRef.current
        ) {
          return;
        }

        if (
          !recognizingRef.current
        ) {
          return;
        }

        if (
          !cameraActiveRef.current
        ) {
          return;
        }

        if (
          mlService.status !==
          'connected'
        ) {
          return;
        }

        if (
          inFlightRef.current
        ) {
          return;
        }

        const currentVideo =
          videoElementRef.current;

        if (
          !currentVideo
        ) {
          return;
        }

        if (
          currentVideo.readyState <
          HTMLMediaElement
            .HAVE_CURRENT_DATA
        ) {
          return;
        }

        if (
          !currentVideo.videoWidth ||
          !currentVideo.videoHeight
        ) {
          return;
        }

        /*
         * Prevent two frames from
         * being sent simultaneously.
         */
        inFlightRef.current =
          true;

        try {
          ctx.clearRect(
            0,
            0,
            canvas.width,
            canvas.height
          );

          ctx.drawImage(
            currentVideo,
            0,
            0,
            canvas.width,
            canvas.height
          );

          const dataUrl =
            canvas.toDataURL(
              'image/jpeg',
              0.65
            );

          const base64Frame =
            dataUrl.split(
              ','
            )[1];

          if (!base64Frame) {
            inFlightRef.current =
              false;

            return;
          }

          const sent =
            mlService.sendFrame(
              base64Frame
            );

          if (!sent) {
            inFlightRef.current =
              false;
          }
        } catch (error) {
          console.error(
            'Frame capture error:',
            error
          );

          inFlightRef.current =
            false;
        }
      };

    /*
     * Start after a short delay
     * so the video has time to settle.
     */
    const startTimer =
      setTimeout(() => {
        if (
          mountedRef.current &&
          recognizingRef.current &&
          cameraActiveRef.current &&
          mlService.status ===
            'connected'
        ) {
          captureFrame();

          captureIntervalRef.current =
            setInterval(
              captureFrame,
              150
            );
        }
      }, 100);

    return () => {
      clearTimeout(
        startTimer
      );

      if (
        captureIntervalRef.current
      ) {
        clearInterval(
          captureIntervalRef.current
        );

        captureIntervalRef.current =
          null;
      }

      /*
       * Do not disconnect MLService here.
       *
       * This is critical.
       *
       * The capture effect can restart
       * because React state changed.
       * That must NOT close the WebSocket.
       */
      inFlightRef.current =
        false;
    };
  }, [
    isRecognizing,
    isCameraActive,
    backendStatus,
    videoRef,
  ]);

  /*
   * -----------------------------
   * START RECOGNITION
   * -----------------------------
   */
  const startRecognition =
    useCallback(
      async () => {
        console.log(
          '========== START RECOGNITION =========='
        );

        if (
          !isCameraActive
        ) {
          console.warn(
            'Cannot start recognition: camera inactive'
          );

          return;
        }

        recognitionSessionRef.current += 1;

        stableLetterRef.current =
          '';

        stableCountRef.current =
          0;

        lastCommittedRef.current =
          '';

        inFlightRef.current =
          false;

        setBackendError(
          null
        );

        recognizingRef.current =
          true;

        setIsRecognizing(
          true
        );

        try {
          if (
            mlService.status !==
            'connected'
          ) {
            console.log(
              'Connecting ML backend...'
            );

            await mlService.connect();
          }

          console.log(
            'Recognition started'
          );
        } catch (error) {
          console.error(
            'Could not connect to ML backend:',
            error
          );

          recognizingRef.current =
            false;

          setIsRecognizing(
            false
          );

          inFlightRef.current =
            false;

          setBackendError(
            error?.message ||
            'Could not connect to backend.'
          );
        }
      },
      [isCameraActive]
    );

  /*
   * -----------------------------
   * STOP RECOGNITION
   * -----------------------------
   */
  const stopRecognition =
    useCallback(() => {
      console.log(
        '========== STOP RECOGNITION =========='
      );

      recognitionSessionRef.current += 1;

      recognizingRef.current =
        false;

      setIsRecognizing(
        false
      );

      inFlightRef.current =
        false;

      stableLetterRef.current =
        '';

      stableCountRef.current =
        0;

      lastCommittedRef.current =
        '';

      setCurrentSign(
        null
      );

      /*
       * This is the ONLY normal
       * recognition action that
       * intentionally disconnects
       * the WebSocket.
       */
      mlService.disconnect();
    }, []);

  /*
   * -----------------------------
   * CLEAR TRANSLATION
   * -----------------------------
   */
  const clearTranslation =
    useCallback(() => {
      setTranslationText(
        ''
      );

      setHistory(
        []
      );

      lastCommittedRef.current =
        '';

      stableLetterRef.current =
        '';

      stableCountRef.current =
        0;
    }, []);

  /*
   * -----------------------------
   * COPY TRANSLATION
   * -----------------------------
   */
  const copyTranslation =
    useCallback(async () => {
      try {
        await navigator.clipboard.writeText(
          translationText
        );

        setCopyFeedback(
          true
        );

        if (
          copyTimeoutRef.current
        ) {
          clearTimeout(
            copyTimeoutRef.current
          );
        }

        copyTimeoutRef.current =
          setTimeout(() => {
            if (
              mountedRef.current
            ) {
              setCopyFeedback(
                false
              );
            }
          }, 1500);
      } catch (error) {
        console.error(
          'Copy failed:',
          error
        );
      }
    }, [
      translationText,
    ]);

  /*
   * -----------------------------
   * CONNECT BACKEND
   * -----------------------------
   */
  const connectBackend =
    useCallback(async () => {
      setBackendError(
        null
      );

      try {
        await mlService.connect();
      } catch (error) {
        console.error(
          'Backend connection failed:',
          error
        );

        setBackendError(
          error?.message ||
          'Backend connection failed.'
        );
      }
    }, []);

  /*
   * -----------------------------
   * DISCONNECT BACKEND
   * -----------------------------
   */
  const disconnectBackend =
    useCallback(() => {
      recognizingRef.current =
        false;

      setIsRecognizing(
        false
      );

      inFlightRef.current =
        false;

      mlService.disconnect();
    }, []);

  return {
    isRecognizing:
      isCameraActive &&
      isRecognizing,

    backendStatus,

    backendError,

    currentSign,

    translationText,

    history,

    copyFeedback,

    isSimulationMode,

    setIsSimulationMode,

    startRecognition,

    stopRecognition,

    clearTranslation,

    copyTranslation,

    connectBackend,

    disconnectBackend,
  };
}