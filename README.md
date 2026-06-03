# Tracking Module 4 — Cricket Bowling Motion Analysis Tool

A real-time computer vision prototype that analyzes cricket bowling arm motion using a webcam. The project uses pose estimation and hand tracking to estimate elbow extension during a bowling action and provide visual feedback based on a 15-degree threshold.

## Overview

This project was built to explore how computer vision can be used in sports motion analysis. It tracks the bowler’s shoulder, elbow, wrist, and hand landmarks, calculates the elbow angle, and estimates how much the arm extends between shoulder height and ball release.

The system provides a live camera display with visual overlays, wrist trail tracking, elbow angle measurement, and color-coded feedback for legal vs. potentially illegal bowling motion.

## Features

##
- Real-time webcam-based pose tracking
- Shoulder, elbow, and wrist landmark detection
- Elbow angle calculation using body landmarks
- Wrist trail visualization to show bowling arm movement
- Hand landmark tracking for additional motion visibility
- Color-coded feedback based on arm extension
- Keyboard controls for marking ball release and resetting the analysis
- Adjustable bowling arm setting for right-handed or left-handed bowlers

## Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy

## How It Works

The program uses MediaPipe Pose to detect body landmarks and MediaPipe Hands to track hand landmarks. It focuses on the bowling arm and calculates the angle formed by the shoulder, elbow, and wrist.

The analysis begins when the wrist reaches approximately shoulder height. From that point, the program records the starting elbow angle and continues measuring until the user presses the spacebar to mark ball release.

If the measured extension is greater than 15 degrees, the system labels the action as potentially illegal. If the extension stays within the threshold, it labels the action as legal.

## Controls

| Key | Action |
|---|---|
| `Space` | Mark ball release |
| `R` | Reset the analysis |
| `Q` | Quit the program |

## Setup Instructions

1. Clone the repository:

```bash
git clone https://github.com/your-username/Tracking_Module4.git
cd Tracking_Module4
```

2. Install the required libraries:
```bash
pip install opencv-python mediapipe numpy
```

3. Run the program
```bash
python tracker_mod_4.py
```
