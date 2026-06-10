import socket
import RPi.GPIO as GPIO
import time

# GPIO setup
BUZZER_PIN = 12
GPIO.setmode(GPIO.BOARD)
GPIO.setup(BUZZER_PIN, GPIO.OUT)
GPIO.output(BUZZER_PIN, GPIO.LOW)

# Socket setup
HOST = ''          # Listen on all interfaces
PORT = 5000        # Same port as laptop

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind((HOST, PORT))
server.listen(1)

print("🚗 Raspberry Pi Ready - Waiting for pothole alert...")

conn, addr = server.accept()
print(f"Connected to Laptop: {addr}")

try:
    while True:
        data = conn.recv(1024).decode()
        if not data:
            break

        if data == "POTHOLE":
            print("⚠️ Pothole Alert Received!")
            GPIO.output(BUZZER_PIN, GPIO.HIGH)
            time.sleep(1)          # buzzer ON time
            GPIO.output(BUZZER_PIN, GPIO.LOW)

except KeyboardInterrupt:
    print("Stopped by user")

finally:
    GPIO.cleanup()
    conn.close()
    server.close()