# YOLO Fall Detection System

A real-time fall detection system using YOLO object detection that monitors people and detects falls based on body posture analysis. All detections are logged to a CSV file for analysis.

## Features

- Real-time person detection using YOLO
- Fall detection based on aspect ratio analysis
- CSV logging of all detections with timestamps
- Visual feedback with bounding boxes
- Support for webcam and video file input
- Optional video output saving

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. The system will automatically download the YOLOv8 model on first run, or you can provide your own `.pt` file.

## Usage

### Basic Usage (Webcam)
```bash
python fall_detection_system.py
```

### Using a Video File
```bash
python fall_detection_system.py --source path/to/video.mp4
```

### Custom Model and Settings
```bash
python fall_detection_system.py --model yolov8s.pt --confidence 0.6 --save-video
```

### Command Line Arguments

- `--model`: Path to YOLO model file (default: yolov8n.pt)
- `--source`: Video source - 0 for webcam or path to video file
- `--confidence`: Confidence threshold for detections (default: 0.5)
- `--save-video`: Save output video with detections
- `--output`: Output video path (default: fall_detection_output.mp4)

## How It Works

1. **Person Detection**: Uses YOLO to detect people in each frame
2. **Fall Analysis**: Calculates aspect ratio (width/height) of bounding boxes
3. **Fall Detection**: Flags potential falls when aspect ratio > 1.2 (person is wider than tall)
4. **Logging**: Records all detections with timestamps, coordinates, and fall status to CSV

## CSV Output Format

The system creates `fall_detections.csv` with the following columns:
- `timestamp`: Detection timestamp
- `frame_number`: Frame number in video
- `person_count`: Number of people detected
- `fall_detected`: Boolean indicating if fall was detected
- `confidence`: Detection confidence score
- `bbox_x1, bbox_y1, bbox_x2, bbox_y2`: Bounding box coordinates
- `person_height, person_width`: Dimensions of detected person
- `aspect_ratio`: Width/height ratio used for fall detection
- `fall_reason`: Explanation of detection result

## Controls

- Press 'q' to quit
- Press 's' to save current frame as image

## Accuracy Improvements

The system uses aspect ratio analysis for fall detection. For better accuracy:

1. **Adjust threshold**: Modify `fall_threshold` in `detect_fall()` method
2. **Add temporal analysis**: Track person positions across multiple frames
3. **Use pose estimation**: Integrate pose detection for more sophisticated analysis
4. **Train custom model**: Fine-tune YOLO on fall-specific datasets

## Model Files

The system supports any YOLO `.pt` model file. Popular options:
- `yolov8n.pt` - Fastest, lower accuracy
- `yolov8s.pt` - Balanced speed/accuracy
- `yolov8m.pt` - Higher accuracy, slower
- `yolov8l.pt` - Best accuracy, slowest