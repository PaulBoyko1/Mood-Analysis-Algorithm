import cv2

MODEL_PATH = "face_detection_yunet_2023mar.onnx"

# Create YuNet face detector
# score_threshold: confidence needed to keep a detection
# nms_threshold: non-max suppression threshold
# top_k: max number of detections before NMS
detector = cv2.FaceDetectorYN.create(
    MODEL_PATH,
    "",
    (320, 320),
    score_threshold=0.8,
    nms_threshold=0.3,
    top_k=5000
)

cap = cv2.VideoCapture(0)

# Optional: set webcam resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Could not open webcam.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame from webcam.")
        break

    h, w = frame.shape[:2]

    # YuNet needs the current frame size
    detector.setInputSize((w, h))

    _, faces = detector.detect(frame)

    face_count = 0

    if faces is not None:
        for face in faces:
            x, y, bw, bh = face[:4].astype(int)
            score = float(face[-1])

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

            # Draw confidence
            cv2.putText(
                frame,
                f"{score:.2f}",
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # YuNet landmark points:
            # right eye, left eye, nose tip, right mouth corner, left mouth corner
            landmarks = face[4:14].astype(int)
            for i in range(0, len(landmarks), 2):
                lx = landmarks[i]
                ly = landmarks[i + 1]
                cv2.circle(frame, (lx, ly), 2, (0, 0, 255), -1)

            face_count += 1

    cv2.putText(
        frame,
        f"Faces: {face_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.imshow("YuNet Face Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()