from ultralytics import YOLO
import cv2
import os
import socket

MODEL_PATH = "best.pt"
CONF_THRESHOLD = 0.30
IOU_THRESHOLD = 0.45

PI_IP = "10.44.78.20"   # Raspberry Pi IP
PORT = 5000

# check model exists
if not os.path.exists(MODEL_PATH):
    print(f"❌ Model not found: {MODEL_PATH}")
    exit()

# load model
model = YOLO(MODEL_PATH)
print("✅ Model loaded successfully")

# connect to Raspberry Pi
client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client.connect((PI_IP, PORT))
print("🔗 Connected to Raspberry Pi")

# open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Could not open webcam")
    exit()

print("📸 Webcam started — Press 'Q' to exit\n")

alert_sent = False   # debounce flag


while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    results = model.predict(
        frame,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        verbose=False
    )[0]

    annotated_frame = results.plot(line_width=2)

    pothole_detected = False

    # CHECK CONFIDENCE EXPLICITLY
    for box in results.boxes:
        conf = float(box.conf[0])

        print(f"Pothole confidence: {conf:.2%}")

        if conf >= CONF_THRESHOLD:
            pothole_detected = True
            break   # one valid detection is enough

    # SEND ALERT ONLY IF CONFIDENCE PASSES THRESHOLD
    if pothole_detected and not alert_sent:
        print("CONFIDENCE THRESHOLD MET → Sending Alert")
        try:
            client.sendall(b"POTHOLE")
            alert_sent = True
        except:
            print("Failed to send alert")

    if not pothole_detected:
        alert_sent = False   # reset when pothole disappears

    cv2.imshow("Pothole Detection (Webcam)", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("\nExiting webcam detection")
        break

# cleanup
client.close()
cap.release()
cv2.destroyAllWindows()