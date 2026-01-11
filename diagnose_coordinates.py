"""
Diagnostic Tool: Shows coordinate transformation flow
Helps identify where robot positioning goes wrong
"""

import json
import pickle
import os
import struct
from multiprocessing import shared_memory
import time

def get_file_path(filename):
    if not os.path.isabs(filename):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(base_dir, filename)
    return filename

# File paths
CONFIG_FILE = get_file_path("config.json")
HOMOGRAPHY_FILE = get_file_path("homography.pkl")
HOMOGRAPHY_DET_TO_ROBOT = get_file_path("homography_det_to_robot.pkl")

print("\n" + "="*70)
print("COORDINATE TRANSFORMATION DIAGNOSTIC")
print("="*70)

# Check files
print("\n[1] Checking calibration files...")
print("-" * 70)

files_status = {
    "config.json": os.path.exists(CONFIG_FILE),
    "homography.pkl (camera→detection)": os.path.exists(HOMOGRAPHY_FILE),
    "homography_det_to_robot.pkl (detection→robot)": os.path.exists(HOMOGRAPHY_DET_TO_ROBOT)
}

for file, exists in files_status.items():
    status = "✅" if exists else "❌ MISSING"
    print(f"  {file:<50} {status}")

# Load config
print("\n[2] Checking config.json...")
print("-" * 70)
try:
    with open(CONFIG_FILE, 'r') as f:
        config = json.load(f)

    if "camera_offset" in config:
        print(f"  Camera offset found:")
        print(f"    X: {config['camera_offset'].get('x', 0)} mm")
        print(f"    Y: {config['camera_offset'].get('y', 0)} mm")
    else:
        print(f"  ⚠️  No camera_offset in config.json")
        print(f"  → Robot will use homography_det_to_robot.pkl OR detection coords directly")
except Exception as e:
    print(f"  ❌ Error reading config: {e}")

# Check shared memory
print("\n[3] Checking shared memory (vision system)...")
print("-" * 70)

try:
    shm = shared_memory.SharedMemory(name="ModuleData", create=False)
    length = struct.unpack('I', bytes(shm.buf[:4]))[0]

    if length > 0 and length < 4096:
        json_bytes = bytes(shm.buf[4:4+length])
        json_str = json_bytes.decode('utf-8')
        data = json.loads(json_str)

        modules = data.get("modules", [])
        print(f"  ✅ Vision system running")
        print(f"  Modules detected: {len(modules)}")

        if len(modules) > 0:
            print(f"\n  First module detection coordinates:")
            m = modules[0]
            print(f"    Module ID: {m['id']}")
            print(f"    Detection X: {m['x']:.1f} mm")
            print(f"    Detection Y: {m['y']:.1f} mm")
            print(f"    Angle: {m['angle']:.1f}°")
            print(f"    Location: {m.get('location', 'unknown')}")
    else:
        print(f"  ⚠️  Shared memory exists but no data")

    shm.close()
except FileNotFoundError:
    print(f"  ❌ Vision system not running!")
    print(f"  → Start module-visionv2.py first")
except Exception as e:
    print(f"  ❌ Error: {e}")

# Summary
print("\n" + "="*70)
print("DIAGNOSIS")
print("="*70)

if not files_status["homography_det_to_robot.pkl (detection→robot)"]:
    print("\n⚠️  PROBLEM FOUND: Missing homography_det_to_robot.pkl")
    print("\nThis file transforms detection coordinates → robot coordinates")
    print("\nWithout it, the robot uses detection coordinates directly,")
    print("which causes misalignment unless camera_offset is configured.")

    print("\n" + "-"*70)
    print("SOLUTIONS:")
    print("-"*70)

    print("\nOption 1: Run calibration (RECOMMENDED)")
    print("  → python3 calibrate-robot.py")
    print("     This creates homography_det_to_robot.pkl for accurate transformation")

    print("\nOption 2: Add camera offset to config.json")
    print("  → Manually measure offset between camera and robot coordinates")
    print("  → Add to config.json:")
    print('     "camera_offset": {')
    print('       "x": YOUR_X_OFFSET,')
    print('       "y": YOUR_Y_OFFSET')
    print('     }')

    print("\nOption 3: Test with diagnostic pick")
    print("  → Run: python3 test_robot_pick.py")
    print("     This will show you the actual vs expected coordinates")
else:
    print("\n✅ All transformation files exist!")
    print("\nIf robot is still inaccurate, the issue might be:")
    print("  1. Calibration quality - re-run calibrate-robot.py")
    print("  2. Robot coordinate system mismatch")
    print("  3. Physical alignment of camera/robot")

print("\n" + "="*70 + "\n")
