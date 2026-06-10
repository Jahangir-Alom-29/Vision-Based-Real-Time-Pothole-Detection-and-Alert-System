"""
Pothole Detection on Video Files
====================================

This script processes videos with your trained YOLOv8 model.

Requirements:
    pip install ultralytics opencv-python

Usage:
    1. Download 'best.pt' from Google Drive after training
    2. Place it in the same folder as this script
    3. Update VIDEO_PATH to your video file
    4. Run: python detect_video.py
"""

from ultralytics import YOLO
import cv2
import os
from pathlib import Path

# ============================================================================
# CONFIGURATION - CHANGE THESE
# ============================================================================

MODEL_PATH = "best.pt"  # Path to your trained model
VIDEO_PATH = "vid.mp4"  # Input video path (change this!)
OUTPUT_PATH = "vid_output.mp4"  # Output video path

CONF_THRESHOLD = 0.35  # Confidence threshold (0.15-0.4)
                       # Lower = more detections (may include false positives)
                       # Higher = fewer detections (may miss some potholes)

IOU_THRESHOLD = 0.45   # NMS IoU threshold (keep as is)

# ============================================================================
# CHECK FILES EXIST
# ============================================================================

if not os.path.exists(MODEL_PATH):
    print(f"❌ ERROR: Model not found at {MODEL_PATH}")
    print("\nPlease:")
    print("1. Download 'best.pt' from Google Drive")
    print("2. Place it in the same folder as this script")
    print(f"3. Current directory: {os.getcwd()}")
    exit()

if not os.path.exists(VIDEO_PATH):
    print(f"❌ ERROR: Video not found at {VIDEO_PATH}")
    print("\nPlease update VIDEO_PATH in the script to your video file.")
    print(f"Current directory: {os.getcwd()}")
    print(f"Files in directory: {list(Path('.').glob('*.mp4'))}")
    exit()

# ============================================================================
# LOAD MODEL
# ============================================================================

print("="*70)
print("🚗 POTHOLE DETECTION - VIDEO PROCESSING")
print("="*70)
print(f"\n📦 Loading model: {MODEL_PATH}...")

try:
    model = YOLO(MODEL_PATH)
    print(f"✅ Model loaded successfully!\n")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# ============================================================================
# VIDEO PROCESSING
# ============================================================================

# Open video
print(f"📹 Opening video: {VIDEO_PATH}...")
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print(f"❌ Error: Could not open video {VIDEO_PATH}")
    exit()

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = total_frames / fps if fps > 0 else 0

print(f"\n📊 Video Information:")
print(f"   Resolution: {width}x{height}")
print(f"   FPS: {fps}")
print(f"   Total Frames: {total_frames}")
print(f"   Duration: {duration:.2f} seconds")
print(f"   Output: {OUTPUT_PATH}\n")

# Setup video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

if not out.isOpened():
    print(f"❌ Error: Could not create output video {OUTPUT_PATH}")
    cap.release()
    exit()

print("🔍 Processing video...")
print("   Press 'q' in the preview window to stop early\n")
print("-"*70)

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    # Run detection
    results = model.predict(
        frame,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        verbose=False
    )[0]
    
    # Draw detections
    annotated_frame = results.plot(line_width=2)
    
    # Print detection info
    if len(results.boxes) > 0:
        for i, box in enumerate(results.boxes):
            conf = float(box.conf[0])
            print(f"   Frame {frame_count}: Pothole detected (confidence: {conf:.2%})")
    
    # Add overlay information
    cv2.putText(annotated_frame, f"Frame: {frame_count}/{total_frames}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (85, 85, 255), 2)
    cv2.putText(annotated_frame, f"Confidence: {CONF_THRESHOLD:.2f}", 
                (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (85, 85, 255), 2)
    
    # Write frame
    out.write(annotated_frame)
    
    # Display preview (comment out these 3 lines for faster processing)
    cv2.imshow('Pothole Detection - Press Q to stop', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("\n⏸️  Processing stopped by user")
        break
    
    # Progress update every 30 frames
    if frame_count % 30 == 0:
        progress = (frame_count / total_frames) * 100
        print(f"   Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")

# Cleanup
cap.release()
out.release()
cv2.destroyAllWindows()