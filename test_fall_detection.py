#!/usr/bin/env python3
"""
Test script for the fall detection system
"""

import cv2
import numpy as np
from fall_detection_system import FallDetectionSystem
import pandas as pd

def create_test_frame_with_person(width=640, height=480, person_standing=True):
    """
    Create a test frame with a simulated person
    
    Args:
        width, height: Frame dimensions
        person_standing: If True, creates standing person; if False, creates fallen person
    
    Returns:
        numpy array: Test frame
    """
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    
    if person_standing:
        # Standing person (taller than wide)
        person_x1, person_y1 = 250, 150
        person_x2, person_y2 = 350, 400
    else:
        # Fallen person (wider than tall)
        person_x1, person_y1 = 200, 300
        person_x2, person_y2 = 450, 380
    
    # Draw a rectangle to simulate a person
    cv2.rectangle(frame, (person_x1, person_y1), (person_x2, person_y2), (100, 100, 100), -1)
    
    return frame, [[person_x1, person_y1, person_x2, person_y2, 0.9]]

def test_fall_detection_logic():
    """Test the fall detection logic with simulated data"""
    print("Testing fall detection logic...")
    
    detector = FallDetectionSystem()
    frame_height = 480
    
    # Test standing person
    standing_bbox = [250, 150, 350, 400]  # height > width
    is_fall, fall_conf, reason, metrics = detector.detect_fall(standing_bbox, 0.9, 0, frame_height)
    print(f"Standing person - Fall detected: {is_fall}, Confidence: {fall_conf:.2f}, Reason: {reason}")
    
    # Test fallen person
    fallen_bbox = [200, 350, 450, 420]  # width > height, near ground
    is_fall, fall_conf, reason, metrics = detector.detect_fall(fallen_bbox, 0.9, 1, frame_height)
    print(f"Fallen person - Fall detected: {is_fall}, Confidence: {fall_conf:.2f}, Reason: {reason}")
    
    return detector

def test_csv_logging():
    """Test CSV logging functionality"""
    print("\nTesting CSV logging...")
    
    detector = FallDetectionSystem()
    frame_height = 480
    
    # Test with standing person (with person ID)
    standing_detections = [[250, 150, 350, 400, 0.9, 0]]
    detector.log_detection(1, standing_detections, frame_height)
    
    # Test with fallen person (with person ID)
    fallen_detections = [[200, 350, 450, 420, 0.85, 1]]
    detector.log_detection(2, fallen_detections, frame_height)
    
    # Test with no person
    detector.log_detection(3, [], frame_height)
    
    # Read and display CSV
    try:
        df = pd.read_csv('fall_detections.csv')
        print("CSV logging successful!")
        print(df.tail())
    except Exception as e:
        print(f"CSV logging failed: {e}")

def test_visual_detection():
    """Test visual detection with simulated frames"""
    print("\nTesting visual detection...")
    
    detector = FallDetectionSystem()
    frame_height = 480
    
    # Create test frames
    standing_frame, standing_detections = create_test_frame_with_person(person_standing=True)
    fallen_frame, fallen_detections = create_test_frame_with_person(person_standing=False)
    
    # Add person IDs to detections
    standing_detections_with_id = [det + [0] for det in standing_detections]
    fallen_detections_with_id = [det + [1] for det in fallen_detections]
    
    # Process frames
    annotated_standing = detector.draw_detections(standing_frame.copy(), standing_detections_with_id, frame_height)
    annotated_fallen = detector.draw_detections(fallen_frame.copy(), fallen_detections_with_id, frame_height)
    
    # Display results
    cv2.imshow('Standing Person Test', annotated_standing)
    cv2.imshow('Fallen Person Test', annotated_fallen)
    
    print("Visual test frames displayed. Press any key to continue...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def main():
    """Run all tests"""
    print("=== YOLO Fall Detection System Tests ===\n")
    
    # Test 1: Fall detection logic
    detector = test_fall_detection_logic()
    
    # Test 2: CSV logging
    test_csv_logging()
    
    # Test 3: Visual detection
    test_visual_detection()
    
    print("\n=== All tests completed ===")
    print("Check 'fall_detections.csv' for logged test data")

if __name__ == "__main__":
    main()