import cv2
import torch
import numpy as np
import pandas as pd
from datetime import datetime
import os
from ultralytics import YOLO
import argparse
from collections import deque
import math

class FallDetectionSystem:
    def __init__(self, model_path='yolov8n.pt', confidence_threshold=0.5):
        """
        Initialize the fall detection system
        
        Args:
            model_path (str): Path to YOLO model file
            confidence_threshold (float): Confidence threshold for detections
        """
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.csv_file = 'fall_detections.csv'
        
        # Advanced fall detection parameters
        self.person_history = {}  # Track person positions over time
        self.fall_confirmation_frames = 5  # Frames to confirm fall
        self.max_history_length = 10  # Maximum frames to keep in history
        self.velocity_threshold = 50  # Pixels per frame for rapid movement
        self.ground_proximity_threshold = 0.8  # Bottom 80% of frame considered ground level
        
        self.setup_csv()
        
    def setup_csv(self):
        """Setup CSV file with headers if it doesn't exist"""
        if not os.path.exists(self.csv_file):
            df = pd.DataFrame(columns=[
                'timestamp', 'frame_number', 'person_id', 'person_count', 
                'fall_detected', 'fall_confidence', 'detection_confidence', 
                'bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2', 
                'person_height', 'person_width', 'aspect_ratio',
                'center_y', 'ground_proximity', 'vertical_velocity',
                'position_stability', 'fall_reason', 'fall_duration'
            ])
            df.to_csv(self.csv_file, index=False)
    
    def calculate_person_center(self, bbox):
        """Calculate center point of person bounding box"""
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        return center_x, center_y
    
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union for two bounding boxes"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def track_person(self, current_detections, frame_height):
        """Track persons across frames and assign IDs"""
        if not hasattr(self, 'next_person_id'):
            self.next_person_id = 0
        
        tracked_detections = []
        
        for detection in current_detections:
            bbox = detection[:4]
            confidence = detection[4]
            
            # Find best matching person from history
            best_match_id = None
            best_iou = 0.3  # Minimum IoU threshold
            
            for person_id, history in self.person_history.items():
                if len(history) > 0:
                    last_bbox = history[-1]['bbox']
                    iou = self.calculate_iou(bbox, last_bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_match_id = person_id
            
            # Assign ID
            if best_match_id is not None:
                person_id = best_match_id
            else:
                person_id = self.next_person_id
                self.next_person_id += 1
                self.person_history[person_id] = deque(maxlen=self.max_history_length)
            
            # Add to history
            center_x, center_y = self.calculate_person_center(bbox)
            self.person_history[person_id].append({
                'bbox': bbox,
                'center': (center_x, center_y),
                'confidence': confidence,
                'frame_height': frame_height
            })
            
            tracked_detections.append([*detection, person_id])
        
        return tracked_detections
    
    def detect_fall(self, bbox, confidence, person_id, frame_height):
        """
        Advanced fall detection using multiple criteria
        
        Args:
            bbox: Bounding box coordinates [x1, y1, x2, y2]
            confidence: Detection confidence
            person_id: Unique person identifier
            frame_height: Height of the video frame
            
        Returns:
            tuple: (is_fall, fall_confidence, fall_reason, metrics)
        """
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        aspect_ratio = width / height if height > 0 else 0
        center_x, center_y = self.calculate_person_center(bbox)
        
        # Initialize metrics
        metrics = {
            'aspect_ratio': aspect_ratio,
            'center_y': center_y,
            'ground_proximity': center_y / frame_height,
            'vertical_velocity': 0,
            'position_stability': 1.0
        }
        
        fall_indicators = []
        fall_confidence = 0.0
        
        # Criterion 1: Aspect Ratio Analysis
        if aspect_ratio > 1.3:  # More strict threshold
            fall_indicators.append(f"High aspect ratio: {aspect_ratio:.2f}")
            fall_confidence += 0.3
        
        # Criterion 2: Ground Proximity
        ground_proximity = center_y / frame_height
        if ground_proximity > self.ground_proximity_threshold:
            fall_indicators.append(f"Near ground level: {ground_proximity:.2f}")
            fall_confidence += 0.2
        
        # Criterion 3: Temporal Analysis
        if person_id in self.person_history and len(self.person_history[person_id]) >= 2:
            history = self.person_history[person_id]
            
            # Calculate vertical velocity
            current_center = history[-1]['center']
            prev_center = history[-2]['center']
            vertical_velocity = current_center[1] - prev_center[1]
            metrics['vertical_velocity'] = vertical_velocity
            
            # Rapid downward movement
            if vertical_velocity > self.velocity_threshold:
                fall_indicators.append(f"Rapid downward movement: {vertical_velocity:.1f}px/frame")
                fall_confidence += 0.3
            
            # Position stability analysis
            if len(history) >= 3:
                recent_centers = [h['center'] for h in list(history)[-3:]]
                y_positions = [c[1] for c in recent_centers]
                y_variance = np.var(y_positions)
                
                # High variance indicates instability
                if y_variance > 100:  # Threshold for instability
                    fall_indicators.append(f"Position instability: {y_variance:.1f}")
                    fall_confidence += 0.2
                
                metrics['position_stability'] = 1.0 / (1.0 + y_variance / 100)
        
        # Criterion 4: Size Analysis (person appears larger when fallen)
        person_area = width * height
        frame_area = frame_height * (frame_height * 4/3)  # Assume 4:3 aspect ratio
        relative_size = person_area / frame_area
        
        if relative_size > 0.15:  # Person takes up significant portion of frame
            fall_indicators.append(f"Large relative size: {relative_size:.3f}")
            fall_confidence += 0.1
        
        # Criterion 5: Bounding box height analysis
        if height < width * 0.8:  # Person height less than 80% of width
            fall_indicators.append(f"Low height/width ratio: {height/width:.2f}")
            fall_confidence += 0.2
        
        # Final decision
        is_fall = fall_confidence > 0.5  # Require multiple indicators
        
        if is_fall:
            fall_reason = "Fall detected: " + "; ".join(fall_indicators)
        else:
            fall_reason = "Normal posture"
        
        return is_fall, fall_confidence, fall_reason, metrics
    
    def log_detection(self, frame_number, detections, frame_height):
        """
        Log detection results to CSV file
        
        Args:
            frame_number (int): Current frame number
            detections: Tracked detection results with person IDs
            frame_height (int): Height of the video frame
        """
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
        
        if len(detections) == 0:
            # Log frame with no person detected
            new_row = {
                'timestamp': timestamp,
                'frame_number': frame_number,
                'person_id': -1,
                'person_count': 0,
                'fall_detected': False,
                'fall_confidence': 0.0,
                'detection_confidence': 0.0,
                'bbox_x1': 0, 'bbox_y1': 0, 'bbox_x2': 0, 'bbox_y2': 0,
                'person_height': 0, 'person_width': 0,
                'aspect_ratio': 0, 'center_y': 0, 'ground_proximity': 0,
                'vertical_velocity': 0, 'position_stability': 0,
                'fall_reason': 'No person detected',
                'fall_duration': 0
            }
            
            df = pd.DataFrame([new_row])
            df.to_csv(self.csv_file, mode='a', header=False, index=False)
            return
        
        # Process each person detection
        for detection in detections:
            bbox = detection[:4]
            confidence = detection[4]
            person_id = detection[5]
            
            is_fall, fall_confidence, fall_reason, metrics = self.detect_fall(
                bbox, confidence, person_id, frame_height
            )
            
            # Calculate fall duration
            fall_duration = 0
            if person_id in self.person_history:
                history = self.person_history[person_id]
                # Count consecutive frames with fall detection
                for i in range(len(history)-1, -1, -1):
                    if hasattr(history[i], 'was_fall') and history[i].was_fall:
                        fall_duration += 1
                    else:
                        break
            
            x1, y1, x2, y2 = bbox
            person_width = x2 - x1
            person_height = y2 - y1
            
            new_row = {
                'timestamp': timestamp,
                'frame_number': frame_number,
                'person_id': person_id,
                'person_count': len(detections),
                'fall_detected': is_fall,
                'fall_confidence': fall_confidence,
                'detection_confidence': confidence,
                'bbox_x1': int(x1), 'bbox_y1': int(y1),
                'bbox_x2': int(x2), 'bbox_y2': int(y2),
                'person_height': int(person_height),
                'person_width': int(person_width),
                'aspect_ratio': metrics['aspect_ratio'],
                'center_y': metrics['center_y'],
                'ground_proximity': metrics['ground_proximity'],
                'vertical_velocity': metrics['vertical_velocity'],
                'position_stability': metrics['position_stability'],
                'fall_reason': fall_reason,
                'fall_duration': fall_duration
            }
            
            df = pd.DataFrame([new_row])
            df.to_csv(self.csv_file, mode='a', header=False, index=False)
    
    def draw_detections(self, frame, detections, frame_height):
        """
        Draw bounding boxes and fall status on frame
        
        Args:
            frame: Input frame
            detections: Detection results with person IDs
            frame_height: Height of the video frame
            
        Returns:
            frame: Annotated frame
        """
        for detection in detections:
            bbox = detection[:4]
            confidence = detection[4]
            person_id = detection[5]
            
            is_fall, fall_confidence, fall_reason, metrics = self.detect_fall(
                bbox, confidence, person_id, frame_height
            )
            
            x1, y1, x2, y2 = map(int, bbox)
            
            # Choose color based on fall confidence
            if is_fall:
                if fall_confidence > 0.8:
                    color = (0, 0, 255)  # Red for high confidence fall
                else:
                    color = (0, 165, 255)  # Orange for medium confidence fall
            else:
                color = (0, 255, 0)  # Green for normal
            
            # Draw bounding box with thickness based on confidence
            thickness = 3 if is_fall else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw person ID
            id_label = f"ID: {person_id}"
            cv2.putText(frame, id_label, (x1, y1-40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Draw fall status
            if is_fall:
                status_label = f"FALL! Conf: {fall_confidence:.2f}"
            else:
                status_label = f"Normal ({confidence:.2f})"
            cv2.putText(frame, status_label, (x1, y1-25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw metrics
            metrics_label = f"AR: {metrics['aspect_ratio']:.2f} | GP: {metrics['ground_proximity']:.2f}"
            cv2.putText(frame, metrics_label, (x1, y2+15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            if metrics['vertical_velocity'] != 0:
                velocity_label = f"V: {metrics['vertical_velocity']:.1f}px/f"
                cv2.putText(frame, velocity_label, (x1, y2+30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # Draw center point
            center_x, center_y = self.calculate_person_center(bbox)
            cv2.circle(frame, (int(center_x), int(center_y)), 3, color, -1)
        
        # Draw ground line
        ground_y = int(frame_height * self.ground_proximity_threshold)
        cv2.line(frame, (0, ground_y), (frame.shape[1], ground_y), (255, 255, 0), 1)
        cv2.putText(frame, "Ground Level", (10, ground_y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        return frame
    
    def process_video(self, video_source=0, save_output=False, output_path='fall_detection_output.mp4'):
        """
        Process video stream for fall detection
        
        Args:
            video_source: Video source (0 for webcam, or path to video file)
            save_output (bool): Whether to save output video
            output_path (str): Path to save output video
        """
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            print(f"Error: Could not open video source {video_source}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup video writer if saving output
        out = None
        if save_output:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_number = 0
        print("Starting fall detection system...")
        print("Press 'q' to quit, 's' to save current frame")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_number += 1
                
                # Run YOLO detection
                results = self.model(frame, conf=self.confidence_threshold, classes=[0])  # class 0 is 'person'
                
                # Extract person detections
                detections = []
                if results[0].boxes is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    confidences = results[0].boxes.conf.cpu().numpy()
                    
                    for box, conf in zip(boxes, confidences):
                        detections.append([*box, conf])
                
                # Track persons and assign IDs
                tracked_detections = self.track_person(detections, height)
                
                # Log detections
                self.log_detection(frame_number, tracked_detections, height)
                
                # Draw detections on frame
                annotated_frame = self.draw_detections(frame.copy(), tracked_detections, height)
                
                # Count falls
                fall_count = 0
                for detection in tracked_detections:
                    bbox = detection[:4]
                    confidence = detection[4]
                    person_id = detection[5]
                    is_fall, _, _, _ = self.detect_fall(bbox, confidence, person_id, height)
                    if is_fall:
                        fall_count += 1
                
                # Add frame info
                info_text = f"Frame: {frame_number} | Persons: {len(tracked_detections)} | Falls: {fall_count}"
                cv2.putText(annotated_frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Display frame
                cv2.imshow('Fall Detection System', annotated_frame)
                
                # Save frame if requested
                if save_output and out is not None:
                    out.write(annotated_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    cv2.imwrite(f'fall_detection_frame_{frame_number}.jpg', annotated_frame)
                    print(f"Saved frame {frame_number}")
                
        except KeyboardInterrupt:
            print("\nStopping fall detection system...")
        
        finally:
            cap.release()
            if out is not None:
                out.release()
            cv2.destroyAllWindows()
            print(f"Detection results saved to {self.csv_file}")

def main():
    parser = argparse.ArgumentParser(description='YOLO Fall Detection System')
    parser.add_argument('--model', type=str, default='yolov8n.pt', 
                       help='Path to YOLO model file (default: yolov8n.pt)')
    parser.add_argument('--source', type=str, default='0', 
                       help='Video source: 0 for webcam, or path to video file')
    parser.add_argument('--confidence', type=float, default=0.5, 
                       help='Confidence threshold for detections (default: 0.5)')
    parser.add_argument('--save-video', action='store_true', 
                       help='Save output video with detections')
    parser.add_argument('--output', type=str, default='fall_detection_output.mp4', 
                       help='Output video path (default: fall_detection_output.mp4)')
    
    args = parser.parse_args()
    
    # Convert source to int if it's a number (webcam)
    try:
        video_source = int(args.source)
    except ValueError:
        video_source = args.source
    
    # Initialize fall detection system
    fall_detector = FallDetectionSystem(
        model_path=args.model,
        confidence_threshold=args.confidence
    )
    
    # Process video
    fall_detector.process_video(
        video_source=video_source,
        save_output=args.save_video,
        output_path=args.output
    )

if __name__ == "__main__":
    main()