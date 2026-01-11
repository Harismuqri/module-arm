"""
Create identity transformation (detection coords = robot coords)
Use this ONLY if your camera coordinates are already in robot frame
"""

import pickle
import numpy as np
import os

def get_file_path(filename):
    if not os.path.isabs(filename):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(base_dir, filename)
    return filename

# Create 3x3 identity homography matrix
H_identity = np.eye(3, dtype=np.float64)

output_file = get_file_path("homography_det_to_robot.pkl")

with open(output_file, 'wb') as f:
    pickle.dump(H_identity, f)

print("✅ Created identity transformation:")
print(f"   {output_file}")
print("\nThis assumes detection coordinates = robot coordinates")
print("If robot is still inaccurate, you need proper calibration!")
print("\nRun: python3 calibrate-robot.py")
