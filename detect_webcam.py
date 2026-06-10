from ultralytics import YOLO
import cv2
import os

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_PATH = "best.pt"
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45

# ============================================================================
# CHECK MODEL
# ============================================================================

if not os.path.exists(MODEL_PATH):
    print(f"❌ Model not found: {MODEL_PATH}")
    exit()

# ============================================================================
# LOAD MODEL
# ============================================================================

print("🚗 POTHOLE DETECTION - WEBCAM MODE")
model = YOLO(MODEL_PATH)
print("✅ Model loaded successfully")

# ============================================================================
# OPEN WEBCAM
# ============================================================================

cap = cv2.VideoCapture(0)  # 0 = laptop webcam

if not cap.isOpened():
    print("❌ Could not open webcam")
    exit()

print("📸 Webcam started — Press 'Q' to exit\n")

frame_count = 0

# ============================================================================
# LIVE DETECTION LOOP
# ============================================================================

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    frame_count += 1

    # YOLO detection
    results = model.predict(
        frame,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        verbose=False
    )[0]

    annotated_frame = results.plot(line_width=2)

    # Print detection info
    if len(results.boxes) > 0:
        for box in results.boxes:
            conf = float(box.conf[0])
            print(f"🕳️  Pothole detected | Confidence: {conf:.2%}")

    # Overlay info
    cv2.putText(
        annotated_frame,
        f"Frame: {frame_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (85, 85, 255),
        2
    )

    cv2.imshow("Pothole Detection (Webcam)", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("\n👋 Exiting webcam detection")
        break

# ============================================================================
# CLEANUP
# ============================================================================

cap.release()
cv2.destroyAllWindows()