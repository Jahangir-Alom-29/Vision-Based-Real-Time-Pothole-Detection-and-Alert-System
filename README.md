# Vision-Based Real-Time Pothole Detection and Alert System

## Overview

This project presents a vision-based real-time pothole detection and alert system designed for moving vehicles. The system utilizes a YOLOv8 object detection model running on a Raspberry Pi to identify potholes from a live camera feed and provide immediate alerts to the driver.

## Features

* Real-time pothole detection using YOLOv8
* Live video processing through webcam or Raspberry Pi camera
* Wireless alert transmission using TCP socket communication
* GPIO-controlled buzzer alert system
* Lightweight implementation suitable for embedded platforms

## System Architecture

The system consists of two Raspberry Pi units:

1. **Detection Unit**

   * Captures live video feed.
   * Runs the trained YOLOv8 model.
   * Detects potholes in real time.
   * Sends alert messages over a TCP connection.

2. **Alert Unit**

   * Receives alert messages from the detection unit.
   * Activates a buzzer through GPIO pins to warn the driver.

## Applications

* Smart transportation systems
* Road condition monitoring
* Driver assistance systems
* Autonomous and connected vehicles

## Technologies Used

* Python
* YOLOv8 (Ultralytics)
* OpenCV
* Raspberry Pi
* TCP Socket Programming
* GPIO Control

## Future Enhancements

* Integration with GPS for pothole location mapping
* Cloud-based pothole reporting and analytics
* Speed breaker and road anomaly detection
* Mobile application for real-time notifications
* Automatic road condition database generation

## Authors

Developed as an academic project for real-time road safety enhancement using computer vision and embedded systems.
