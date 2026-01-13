"""
Test homography transformation
Run this to verify vision → robot coordinate conversion
"""

import pickle
import numpy as np
import cv2

def get_file_path(filename):
    import os
    if not os.path.isabs(filename):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(base_dir, filename)
    return filename

# Load homography
try:
    with open(get_file_path("homography_det_to_robot.pkl"), 'rb') as f:
        H = pickle.load(f)
    print("[✓] Loaded homography_det_to_robot.pkl")
except:
    print("[✗] Failed to load homography_det_to_robot.pkl")
    H = None

def transform(x, y):
    """Transform vision → robot"""
    if H is None:
        return x, y
    
    vision_pt = np.array([[[x, y]]], dtype=np.float32)
    robot_pt = cv2.perspectiveTransform(vision_pt, H).reshape(-1, 2)[0]
    return float(robot_pt[0]), float(robot_pt[1])

print("\n" + "="*70)
print("TEST TRANSFORMATION")
print("="*70)

# Test with known calibration points
test_points = [
    ("Point 1", 387.4, -78.9, 387.1, -78.9),
    ("Point 5", 127.1, 340.0, 108.2, 311.4),
    ("Point 8", 256.7, -80.8, 391.6, 118.6),
]

for name, det_x, det_y, expected_x, expected_y in test_points:
    robot_x, robot_y = transform(det_x, det_y)
    error_x = robot_x - expected_x
    error_y = robot_y - expected_y
    
    print(f"\n{name}:")
    print(f"  Vision:   ({det_x:.1f}, {det_y:.1f})")
    print(f"  Expected: ({expected_x:.1f}, {expected_y:.1f})")
    print(f"  Got:      ({robot_x:.1f}, {robot_y:.1f})")
    print(f"  Error:    ({error_x:+.1f}, {error_y:+.1f}) mm")
    
    if abs(error_x) < 5 and abs(error_y) < 5:
        print(f"  Status:   ✓ GOOD")
    else:
        print(f"  Status:   ✗ BAD - Homography error!")

print("\n" + "="*70)
print("TEST PICKUP AREA")
print("="*70)

# Test pickup area example
pickup_x, pickup_y = 180.0, 120.0
robot_x, robot_y = transform(pickup_x, pickup_y)

print(f"\nModule detected at vision: ({pickup_x:.1f}, {pickup_y:.1f})")
print(f"Robot should go to:        ({robot_x:.1f}, {robot_y:.1f})")
print(f"\nPickup area bounds (vision): 124.6 to 258.3 X, -90 to 344 Y")
print(f"Is ({pickup_x}, {pickup_y}) in pickup? {124.6 < pickup_x < 258.3}")

print("\n" + "="*70)
print("TEST TRAY SLOTS")
print("="*70)

slots = [
    ("[0,0]", 274.2, 19.5),
    ("[0,1]", 293.7, 19.5),
    ("[1,0]", 274.2, 235.0),
]

for name, slot_x, slot_y in slots:
    # These are already in robot coordinates, no transform needed
    print(f"\n{name}: Robot goes to ({slot_x:.1f}, {slot_y:.1f}) directly")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print("Pick: Vision coords → Transform → Robot coords")
print("Place: Slot coords already in robot coords (no transform)")
print("="*70)