"""
Update placement offset in calibration.json
Changes Y offset from -9.9mm to -8.0mm
"""

import json

def get_file_path(filename):
    import os
    if not os.path.isabs(filename):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(base_dir, filename)
    return filename

# Load calibration
cal_file = get_file_path("calibration.json")
with open(cal_file, 'r') as f:
    cal = json.load(f)

print("Updating placement offsets...")
print("="*60)

# New offset
NEW_OFFSET_Y = -9.93

# Update all slots
for row in cal['grid']:
    for slot in row:
        old_placement_y = slot['placement_y']
        new_placement_y = slot['y_mm'] + NEW_OFFSET_Y
        slot['placement_y'] = new_placement_y
        
        print(f"[{slot['row']},{slot['col']}]: {old_placement_y:.1f} → {new_placement_y:.1f} mm")

# Save updated calibration
with open(cal_file, 'w') as f:
    json.dump(cal, f, indent=2)

print("\n" + "="*60)
print(f"✅ Updated calibration.json")
print(f"All slots now have Y offset = {NEW_OFFSET_Y} mm")
print("="*60)