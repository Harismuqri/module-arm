"""
Create Identity Homography Matrix
This creates homography_det_to_robot.pkl as an identity matrix
Meaning: detection coordinates = robot coordinates (no transformation)

Run this if you need a temporary fix. For proper calibration, run:
  python3 calibrate-robot.py
"""

import pickle
import numpy as np
import os

def get_file_path(filename):
    """Get absolute path for file in script directory."""
    if not os.path.isabs(filename):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(base_dir, filename)
    return filename

# Create identity homography matrix (3x3)
# This means: detection coordinates = robot coordinates (no transformation)
H_identity = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0]
], dtype=np.float64)

filepath = get_file_path('homography_det_to_robot.pkl')

# Save it
with open(filepath, 'wb') as f:
    pickle.dump(H_identity, f)

print(f"✅ Created identity homography matrix: {filepath}")
print(f"\nMatrix:")
print(H_identity)
print(f"\nThis means: detection coordinates = robot coordinates (no transformation)")
print(f"\n⚠️  WARNING: This is a temporary workaround!")
print(f"If robot still picks/places incorrectly, you need to run:")
print(f"  python3 calibrate-robot.py")
print(f"to create a proper transformation matrix based on your actual robot calibration.")
