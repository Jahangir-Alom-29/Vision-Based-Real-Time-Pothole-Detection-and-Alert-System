"""
Pothole Detection from Video using Roboflow Pretrained Model
Model: pothole-voxrl/1
API: Roboflow Hosted API
"""

import cv2
import numpy as np
from roboflow import Roboflow
import os
from datetime import datetime
import requests
import time


class PotholeDetector:
    def __init__(self, api_key, model_id="pothole-voxrl/1"):
        
        print("Initializing Roboflow...")
        rf = Roboflow(api_key=api_key)
        
        # Parse model_id to get workspace and version
        workspace_id, version = model_id.split('/')
        
        # Get the project and model
        project = rf.workspace().project(workspace_id)
        self.model = project.version(version).model
        
        print(f"Model '{model_id}' loaded successfully!")
        
        
    def detect_frame(self, frame, confidence=40, overlap=30):
        """
        Detect potholes in a single frame
        
        Args:
            frame: OpenCV frame (BGR format)
            confidence (int): Confidence threshold (0-100)
            overlap (int): Overlap threshold for NMS (0-100)
            
        Returns:
            dict: Detection results
        """
        # Convert BGR to RGB for Roboflow
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Save temporary image for API (Roboflow API expects file path or URL)
        temp_path = "temp_frame.jpg"
        cv2.imwrite(temp_path, frame)
        
        # Perform prediction with retry logic
        max_retries = 3
        retry_count = 0
        predictions = None
        
        while retry_count < max_retries:
            try:
                predictions = self.model.predict(temp_path, confidence=confidence, overlap=overlap)
                break  # Success, exit retry loop
            except requests.exceptions.Timeout:
                retry_count += 1
                if retry_count < max_retries:
                    print(f"⚠️ Timeout (attempt {retry_count}/{max_retries}), retrying...")
                    time.sleep(2)  # Wait before retry
                else:
                    print(f"❌ Failed after {max_retries} attempts")
                    predictions = None
            except requests.exceptions.RequestException as e:
                retry_count += 1
                if retry_count < max_retries:
                    print(f"⚠️ Network error (attempt {retry_count}/{max_retries}): {str(e)[:50]}")
                    time.sleep(2)
                else:
                    print(f"❌ Network error after {max_retries} attempts")
                    predictions = None
            except Exception as e:
                print(f"⚠️ Unexpected error: {str(e)[:50]}")
                predictions = None
                break
        
        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        return predictions
    
    def annotate_frame(self, frame, predictions):
        """
        Annotate frame with detection results
        
        Args:
            frame: OpenCV frame
            predictions: Prediction results from Roboflow
            
        Returns:
            Annotated frame
        """
        annotated_frame = frame.copy()
        
        # Parse predictions
        if hasattr(predictions, 'json') and 'predictions' in predictions.json():
            detections = predictions.json()['predictions']
            
            for detection in detections:
                # Extract bounding box coordinates
                x = int(detection['x'] - detection['width'] / 2)
                y = int(detection['y'] - detection['height'] / 2)
                w = int(detection['width'])
                h = int(detection['height'])
                
                confidence = detection['confidence']
                class_name = detection['class']
                
                # Draw bounding box
                cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                
                # Draw label with confidence
                label = f"{class_name}: {confidence:.2f}"
                cv2.putText(annotated_frame, label, (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        return annotated_frame
    
    def process_video(self, video_path, output_path=None, confidence=40, overlap=30, 
                     skip_frames=1, display=True):
        
        # Open video file
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\nVideo Info:")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        print(f"  Total Frames: {total_frames}")
        print(f"  Duration: {total_frames/fps:.2f} seconds")
        print(f"\nProcessing every {skip_frames} frame(s)...")
        
        # Setup video writer if output path is specified
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"Saving output to: {output_path}")
        
        # Statistics
        stats = {
            'total_frames_processed': 0,
            'frames_with_detections': 0,
            'total_potholes_detected': 0,
            'processing_time': 0
        }
        
        frame_count = 0
        start_time = datetime.now()
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                frame_count += 1
                
                # Skip frames if specified
                if frame_count % skip_frames != 0:
                    if out:
                        out.write(frame)
                    continue
                
                # Detect potholes
                predictions = self.detect_frame(frame, confidence, overlap)
                
                # Annotate frame
                annotated_frame = self.annotate_frame(frame, predictions)
                
                # Update statistics
                stats['total_frames_processed'] += 1
                if hasattr(predictions, 'json') and 'predictions' in predictions.json():
                    num_detections = len(predictions.json()['predictions'])
                    if num_detections > 0:
                        stats['frames_with_detections'] += 1
                        stats['total_potholes_detected'] += num_detections
                
                # Write frame to output video
                if out:
                    out.write(annotated_frame)
                
                # Display frame
                if display:
                    cv2.imshow('Pothole Detection', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\nStopped by user")
                        break
                
                # Progress update
                if frame_count % (fps * 5) == 0:  # Every 5 seconds
                    progress = (frame_count / total_frames) * 100
                    print(f"Progress: {progress:.1f}% | Potholes detected: {stats['total_potholes_detected']}")
        
        finally:
            # Cleanup
            cap.release()
            if out:
                out.release()
            if display:
                cv2.destroyAllWindows()
            
            # Calculate processing time
            end_time = datetime.now()
            stats['processing_time'] = (end_time - start_time).total_seconds()
        
        # Print final statistics
        print("\n" + "="*50)
        print("PROCESSING COMPLETE")
        print("="*50)
        print(f"Total frames processed: {stats['total_frames_processed']}")
        print(f"Frames with detections: {stats['frames_with_detections']}")
        print(f"Total potholes detected: {stats['total_potholes_detected']}")
        print(f"Processing time: {stats['processing_time']:.2f} seconds")
        if stats['total_frames_processed'] > 0:
            print(f"Average: {stats['processing_time']/stats['total_frames_processed']:.3f} sec/frame")
        
        return stats


def main():
    """
    Main function to run pothole detection
    """
    print("="*50)
    print("POTHOLE DETECTION SYSTEM")
    print("Using Roboflow Model: pothole-voxrl/1")
    print("="*50)
    
    api_key = "SiXoiqYMYMKQaT7ypUIK"

    # Initialize detector
    try:
        detector = PotholeDetector(api_key=api_key, model_id="pothole-voxrl/1")
    except Exception as e:
        print(f"\nError initializing detector: {e}")
        print("\nPlease check:")
        print("- Your API key is correct")
        print("- You have internet connection")
        print("- The model 'pothole-voxrl/1' is accessible")
        return
    
    # Set your video path here
    video_path = "vid.mp4"
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return
    
    # Output will always be saved
    output_path = "output_pothole_detection.mp4"
    
    # Configuration
    print("\n--- Configuration ---")
    confidence = 70  # Threshold set to 70
    skip_frames = 10  # Process every 10th frame (change this value to skip frames)
    display = False  # Display disabled for faster processing (change to True to show video)
    
    # Process video
    print("\nStarting detection...")
    print(f"Confidence threshold: {confidence}")
    print(f"Skip frames: {skip_frames}")
    print(f"Display: {display}")
    try:
        stats = detector.process_video(
            video_path=video_path,
            output_path=output_path,
            confidence=confidence,
            skip_frames=skip_frames,
            display=display
        )
        
        if output_path and os.path.exists(output_path):
            print(f"\n✓ Output video saved: {output_path}")
        
        print("\n✓ Detection completed successfully!")
        
    except Exception as e:
        print(f"\nError during processing: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()