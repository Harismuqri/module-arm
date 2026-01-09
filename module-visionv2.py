"""
Complete Module Detection & Tray Grid System - Final Version
- Detects modules using YOLO
- Classifies modules by area (pickup vs tray)
- Shows tray grid with slot occupancy
- Sends only pickup modules to robot via shared memory
"""

import cv2
import numpy as np
import json
import time
import os
from ultralytics import YOLO
from multiprocessing import shared_memory
import struct
import PySpin

# ===========================
# FILE PATH HELPER
# ===========================

def get_file_path(filename):
    """Get absolute path for file in script directory."""
    if not os.path.isabs(filename):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(base_dir, filename)
    return filename

# ===========================
# CONFIGURATION
# ===========================

CAMERA_INDEX = 0
DETECTION_CONFIDENCE = 0.7

MODEL_PATH = get_file_path("module.pt")
CALIBRATION_FILE = get_file_path("calibration.json")
HOMOGRAPHY_FILE = get_file_path("homography.pkl")

print(f"[YOLO] Loading: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
model.overrides['verbose'] = False
print(f"[YOLO] ✅ Loaded")

# Shared Memory
MODULE_MEMORY_NAME = "ModuleData"
MODULE_MEMORY_SIZE = 4096
TRAY_MEMORY_NAME = "TrayData"
TRAY_MEMORY_SIZE = 4096

# ===========================
# LOAD CALIBRATION
# ===========================

def load_calibration():
    """Load all calibration data from single file."""
    try:
        with open(CALIBRATION_FILE, "r") as f:
            calib = json.load(f)
        print(f"[Calibration] ✅ Loaded")
        print(f"  - Grid: {calib['rows']} rows × {calib['cols']} cols")
        print(f"  - Areas: pickup + tray defined")
        return calib
    except FileNotFoundError:
        print(f"[Calibration] ❌ Not found: {CALIBRATION_FILE}")
        print("  Run calibrate-all.py first")
        return None

def load_homography():
    """Load homography calibration."""
    try:
        import pickle
        with open(HOMOGRAPHY_FILE, "rb") as f:
            H = pickle.load(f)
        print(f"[Homography] ✅ Loaded")
        return H
    except FileNotFoundError:
        print(f"[Homography] ❌ Not found: {HOMOGRAPHY_FILE}")
        return None

# ===========================
# SHARED MEMORY
# ===========================

class ModuleDataManager:
    """Manages shared memory for module detections."""
    
    def __init__(self, name=MODULE_MEMORY_NAME, size=MODULE_MEMORY_SIZE):
        self.name = name
        self.size = size
        self.shm = None
        self._initialize()
    
    def _initialize(self):
        try:
            self.shm = shared_memory.SharedMemory(name=self.name, create=True, size=self.size)
            print(f"[SHM] Created: {self.name}")
            self._write_data({"modules": [], "timestamp": 0})
        except FileExistsError:
            self.shm = shared_memory.SharedMemory(name=self.name, create=False)
            print(f"[SHM] Attached: {self.name}")
    
    def _write_data(self, data):
        try:
            json_str = json.dumps(data)
            json_bytes = json_str.encode('utf-8')
            if len(json_bytes) > self.size - 4:
                return False
            self.shm.buf[:4] = struct.pack('I', len(json_bytes))
            self.shm.buf[4:4+len(json_bytes)] = json_bytes
            return True
        except Exception as e:
            print(f"[ERROR] Write failed: {e}")
            return False
    
    def update_modules(self, modules):
        data = {"modules": modules, "timestamp": time.time()}
        return self._write_data(data)
    
    def cleanup(self):
        if self.shm:
            try:
                self.shm.close()
                self.shm.unlink()
                print(f"[SHM] Cleaned: {self.name}")
            except:
                pass


class TrayDataManager:
    """Manages shared memory for tray grid status."""
    
    def __init__(self, name=TRAY_MEMORY_NAME, size=TRAY_MEMORY_SIZE):
        self.name = name
        self.size = size
        self.shm = None
        self._initialize()
    
    def _initialize(self):
        try:
            self.shm = shared_memory.SharedMemory(name=self.name, create=True, size=self.size)
            print(f"[SHM] Created: {self.name}")
            self._write_data({"grid": [], "timestamp": 0})
        except FileExistsError:
            self.shm = shared_memory.SharedMemory(name=self.name, create=False)
            print(f"[SHM] Attached: {self.name}")
    
    def _write_data(self, data):
        try:
            json_str = json.dumps(data)
            json_bytes = json_str.encode('utf-8')
            if len(json_bytes) > self.size - 4:
                return False
            self.shm.buf[:4] = struct.pack('I', len(json_bytes))
            self.shm.buf[4:4+len(json_bytes)] = json_bytes
            return True
        except Exception as e:
            print(f"[ERROR] Write failed: {e}")
            return False
    
    def update_grid(self, grid):
        data = {"grid": grid, "timestamp": time.time()}
        return self._write_data(data)
    
    def cleanup(self):
        if self.shm:
            try:
                self.shm.close()
                self.shm.unlink()
                print(f"[SHM] Cleaned: {self.name}")
            except:
                pass

# ===========================
# UTILITIES
# ===========================

def convert_pyspin_image_to_cv2(image):
    if not image.IsValid():
        return None
    img_array = image.GetNDArray()
    if len(img_array.shape) == 2:
        return cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
    elif len(img_array.shape) == 3:
        return img_array
    return None

def transform_points(points, H):
    pts = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(pts, H)
    return warped.reshape(-1, 2)

def get_angle(obb_pts):
    v1 = obb_pts[1] - obb_pts[0]
    v2 = obb_pts[2] - obb_pts[1]
    len1 = np.linalg.norm(v1)
    len2 = np.linalg.norm(v2)
    long_vec = v1 if len1 >= len2 else v2
    angle_rad = np.arctan2(long_vec[1], long_vec[0])
    angle_deg = np.degrees(angle_rad)
    if angle_deg < 0:
        angle_deg += 180
    return angle_deg

# ===========================
# DETECTION & CLASSIFICATION
# ===========================

def detect_modules(frame, H):
    """Detect modules using YOLO."""
    results = model(frame, conf=DETECTION_CONFIDENCE)
    obb_preds = results[0].obb
    
    modules = []
    if obb_preds is None:
        return modules
    
    for i, obb in enumerate(obb_preds, 1):
        if hasattr(obb, "xyxyxyxy"):
            corners = obb.xyxyxyxy.cpu().numpy().reshape(-1, 2)
        elif hasattr(obb, "xyxy"):
            corners = obb.xyxy.cpu().numpy().reshape(-1, 2)
        else:
            continue
        
        transformed = transform_points(corners, H)
        center = np.mean(transformed, axis=0)
        x_mm, y_mm = center[0], center[1]
        angle_deg = get_angle(transformed)
        
        side1 = np.linalg.norm(transformed[1] - transformed[0])
        side2 = np.linalg.norm(transformed[2] - transformed[1])
        width_mm = max(side1, side2)
        height_mm = min(side1, side2)
        
        modules.append({
            "id": i,
            "x": float(round(x_mm, 1)),
            "y": float(round(y_mm, 1)),
            "angle": float(round(angle_deg, 2)),
            "width": float(round(width_mm, 1)),
            "height": float(round(height_mm, 1)),
            "corners_pixel": corners.tolist(),
            "corners_real": transformed.tolist()
        })
    
    return modules

def classify_modules(modules, areas_data):
    """Classify modules as pickup or tray."""
    pickup_area = areas_data['pickup_area']
    tray_area = areas_data['tray_area']
    
    pickup_modules = []
    tray_modules = []
    
    for module in modules:
        x, y = module['x'], module['y']
        
        # Check if in pickup area
        if (pickup_area['x_min'] <= x <= pickup_area['x_max'] and
            pickup_area['y_min'] <= y <= pickup_area['y_max']):
            module['location'] = 'pickup'
            pickup_modules.append(module)
        
        # Check if in tray area
        elif (tray_area['x_min'] <= x <= tray_area['x_max'] and
              tray_area['y_min'] <= y <= tray_area['y_max']):
            module['location'] = 'tray'
            tray_modules.append(module)
    
    return pickup_modules, tray_modules

def check_slot_occupancy(grid_data, tray_modules):
    """Check which slots are occupied by tray modules."""
    grid = grid_data['grid']
    
    for row_data in grid:
        for slot in row_data:
            slot['occupied'] = False
            
            # Use placement coordinates if available, otherwise use center
            target_x = slot.get('placement_x', slot['x_mm'])
            target_y = slot.get('placement_y', slot['y_mm'])
            
            for module in tray_modules:
                dx = module['x'] - target_x
                dy = module['y'] - target_y
                dist = np.sqrt(dx**2 + dy**2)
                
                if dist < (slot['width_mm'] / 2):
                    slot['occupied'] = True
                    slot['module_id'] = module['id']
                    break
    
    return grid

# ===========================
# VISUALIZATION
# ===========================

def draw_areas(frame, areas_data, H_inv):
    """Draw pickup and tray areas."""
    pickup_area = areas_data['pickup_area']
    tray_area = areas_data['tray_area']
    
    # Draw pickup area (yellow)
    pickup_corners = [
        [pickup_area['x_min'], pickup_area['y_min']],
        [pickup_area['x_max'], pickup_area['y_min']],
        [pickup_area['x_max'], pickup_area['y_max']],
        [pickup_area['x_min'], pickup_area['y_max']]
    ]
    
    pickup_px = []
    for corner in pickup_corners:
        corner_mm = np.array([[corner]], dtype=np.float32).reshape(-1, 1, 2)
        corner_px = cv2.perspectiveTransform(corner_mm, H_inv).reshape(-1, 2)[0]
        pickup_px.append(corner_px.astype(int))
    
    cv2.polylines(frame, [np.array(pickup_px)], True, (0, 255, 255), 3)
    cv2.putText(frame, "PICKUP AREA", tuple(pickup_px[0] + [10, 30]),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    # Draw tray area (magenta)
    tray_corners = [
        [tray_area['x_min'], tray_area['y_min']],
        [tray_area['x_max'], tray_area['y_min']],
        [tray_area['x_max'], tray_area['y_max']],
        [tray_area['x_min'], tray_area['y_max']]
    ]
    
    tray_px = []
    for corner in tray_corners:
        corner_mm = np.array([[corner]], dtype=np.float32).reshape(-1, 1, 2)
        corner_px = cv2.perspectiveTransform(corner_mm, H_inv).reshape(-1, 2)[0]
        tray_px.append(corner_px.astype(int))
    
    cv2.polylines(frame, [np.array(tray_px)], True, (255, 0, 255), 3)
    cv2.putText(frame, "TRAY AREA", tuple(tray_px[0] + [10, 30]),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)

def draw_modules(frame, pickup_modules, tray_modules):
    """Draw modules with color based on location."""
    
    # Pickup modules (green)
    for module in pickup_modules:
        corners = np.array(module["corners_pixel"], dtype=np.int32)
        cv2.polylines(frame, [corners], True, (0, 255, 0), 2)
        center = corners.mean(axis=0).astype(int)
        cv2.circle(frame, tuple(center), 5, (0, 255, 0), -1)
        cv2.putText(frame, f"M{module['id']}", tuple(center + [-30, -20]),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"{module['angle']:.0f}°", tuple(center + [-30, 0]),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    # Tray modules (red)
    for module in tray_modules:
        corners = np.array(module["corners_pixel"], dtype=np.int32)
        cv2.polylines(frame, [corners], True, (0, 0, 255), 2)
        center = corners.mean(axis=0).astype(int)
        cv2.circle(frame, tuple(center), 5, (0, 0, 255), -1)
        cv2.putText(frame, f"M{module['id']}", tuple(center + [-30, -20]),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

def draw_tray_grid(frame, grid, H_inv):
    """Draw tray grid slots at placement positions."""
    for row_data in grid:
        for slot in row_data:
            # Use placement coordinates if available, otherwise use center
            target_x = slot.get('placement_x', slot['x_mm'])
            target_y = slot.get('placement_y', slot['y_mm'])
            
            # Transform placement point to pixel
            center_mm = np.array([[[target_x, target_y]]], dtype=np.float32).reshape(-1, 1, 2)
            center_px = cv2.perspectiveTransform(center_mm, H_inv).reshape(-1, 2)[0].astype(int)
            
            color = (0, 0, 255) if slot['occupied'] else (255, 0, 0)
            cv2.circle(frame, tuple(center_px), 8, color, -1)
            
            label = f"[{slot['row']},{slot['col']}]"
            cv2.putText(frame, label, tuple(center_px + [12, 5]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

# ===========================
# MAIN
# ===========================

def main():
    """Main vision system."""
    print("\n" + "="*60)
    print("MODULE DETECTION & TRAY GRID SYSTEM - FINAL")
    print("="*60)
    print("Press ESC to quit")
    print("="*60 + "\n")
    
    # Load calibration
    calib = load_calibration()
    H = load_homography()
    
    if calib is None or H is None:
        print("\n[ERROR] Missing calibration files!")
        return
    
    H_inv = np.linalg.inv(H)
    
    # Extract data from calibration
    grid_data = {
        "grid": calib['grid'],
        "spacing": calib['spacing'],
        "rows": calib['rows'],
        "cols": calib['cols']
    }
    areas_data = {
        "pickup_area": calib['pickup_area'],
        "tray_area": calib['tray_area']
    }
    
    # Initialize shared memory
    module_mgr = ModuleDataManager()
    tray_mgr = TrayDataManager()
    
    # Initialize camera
    system = PySpin.System.GetInstance()
    cam_list = system.GetCameras()
    
    if cam_list.GetSize() == 0:
        print("[ERROR] No cameras!")
        cam_list.Clear()
        system.ReleaseInstance()
        return
    
    cam = cam_list[CAMERA_INDEX]
    cam.Init()
    cam.AcquisitionMode.SetValue(PySpin.AcquisitionMode_Continuous)
    cam.BeginAcquisition()
    print(f"[Camera] ✅ Started")
    
    window_name = "Module Detection & Tray Grid - FINAL"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 960)
    
    try:
        while True:
            image = cam.GetNextImage(1000)
            
            if not image.IsIncomplete():
                frame = convert_pyspin_image_to_cv2(image)
                
                if frame is not None:
                    display = frame.copy()
                    
                    # Detect all modules
                    all_modules = detect_modules(frame, H)
                    
                    # Classify by location
                    pickup_modules, tray_modules = classify_modules(all_modules, areas_data)
                    
                    # Update grid occupancy (only tray modules)
                    grid = check_slot_occupancy(grid_data, tray_modules)
                    
                    # Update shared memory (only pickup modules sent to robot)
                    module_mgr.update_modules(pickup_modules)
                    tray_mgr.update_grid(grid)
                    
                    # Draw visualizations
                    draw_areas(display, areas_data, H_inv)
                    draw_modules(display, pickup_modules, tray_modules)
                    draw_tray_grid(display, grid, H_inv)
                    
                    # Status
                    occupied = sum(1 for row in grid for slot in row if slot['occupied'])
                    total = len(grid) * len(grid[0])
                    status = f"Pickup: {len(pickup_modules)} | Tray: {occupied}/{total}"
                    cv2.putText(display, status, (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    
                    cv2.imshow(window_name, display)
            
            image.Release()
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
    
    finally:
        cam.EndAcquisition()
        cam.DeInit()
        del cam
        cam_list.Clear()
        system.ReleaseInstance()
        cv2.destroyAllWindows()
        module_mgr.cleanup()
        tray_mgr.cleanup()
        print("\n[Done] System stopped\n")


if __name__ == "__main__":
    main()