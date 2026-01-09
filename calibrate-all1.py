"""
Complete Calibration Tool - All-in-One
Step 1: Measure slot dimensions
Step 2: Measure tray dimensions  
Step 3: Calculate grid with spacing adjustment
Step 4: Calibrate pickup area
Step 5: Set slot placement offset
All calibrations in one workflow!
"""

import cv2
import numpy as np
import json
import os
import PySpin
import pickle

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
TRAY_ROWS = 2
TRAY_COLS = 6

GRID_FILE = get_file_path("tray_grid.json")
AREAS_FILE = get_file_path("areas.json")
HOMOGRAPHY_FILE = get_file_path("homography.pkl")

# Global state
calibration_step = 1
points = []
frame_display = None
base_frame = None
H = None
H_inv = None

# Calibration data
slot_measurement = None
grid_data = None
tray_boundary = None
pickup_area = None
offset_x = 0.0

# ===========================
# CAMERA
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

# ===========================
# LOAD HOMOGRAPHY
# ===========================

def load_homography():
    """Load homography."""
    try:
        with open(HOMOGRAPHY_FILE, "rb") as f:
            H = pickle.load(f)
        print(f"[Homography] ✅ Loaded")
        return H
    except FileNotFoundError:
        print(f"[Homography] ❌ Not found")
        return None

def transform_point(point_px, H):
    """Transform pixel to mm."""
    if H is None:
        return None
    point = np.array([[point_px]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(point, H)
    return transformed[0][0]

# ===========================
# STEP 1: SLOT MEASUREMENT
# ===========================

def process_slot_measurement(p1, p2, H):
    """Calculate slot dimensions from 2 points."""
    p1_mm = transform_point(p1, H)
    p2_mm = transform_point(p2, H)
    
    x1, y1 = p1_mm
    x2, y2 = p2_mm
    
    width = abs(x2 - x1)
    height = abs(y2 - y1)
    
    return {
        "width_mm": float(width),
        "height_mm": float(height),
        "p1": [float(x1), float(y1)],
        "p2": [float(x2), float(y2)]
    }

# ===========================
# STEP 2 & 3: AREA MEASUREMENT
# ===========================

def process_4point_area(points, H):
    """Calculate area from 4 clicked points."""
    # Transform all points to mm
    points_mm = [transform_point(pt, H) for pt in points]
    
    # Get min/max from all points
    all_x = [pt[0] for pt in points_mm]
    all_y = [pt[1] for pt in points_mm]
    
    return {
        "x_min": float(min(all_x)),
        "x_max": float(max(all_x)),
        "y_min": float(min(all_y)),
        "y_max": float(max(all_y))
    }

def process_pickup_2point(points, tray_boundary, H):
    """Calculate pickup area from 2 clicked points (left edge) + tray boundary (right edge and Y)."""
    # Transform 2 clicked points to mm
    points_mm = [transform_point(pt, H) for pt in points]
    
    # Get X from clicked points (left edge)
    all_x = [pt[0] for pt in points_mm]
    x_min = min(all_x)
    
    # Get X_MAX from tray boundary (shared right edge)
    x_max = tray_boundary['x_min']
    
    # Get Y from TRAY boundary (same height as tray)
    y_min = tray_boundary['y_min']
    y_max = tray_boundary['y_max']
    
    return {
        "x_min": float(x_min),
        "x_max": float(x_max),
        "y_min": float(y_min),
        "y_max": float(y_max)
    }

# ===========================
# STEP REMOVED: TRAY MEASUREMENT (now using 4-point area)
# ===========================

# ===========================
# GRID CALCULATION
# ===========================

def calculate_grid_with_spacing(slot, tray_boundary, edge_x, gap_x, edge_y, gap_y):
    """Calculate 2x6 grid with custom spacing."""
    slot_width = slot['width_mm']
    slot_height = slot['height_mm']
    
    tray_x_min = tray_boundary['x_min']
    tray_y_min = tray_boundary['y_min']  # Changed: use y_min (top)
    
    grid = []
    for row in range(TRAY_ROWS):
        grid_row = []
        for col in range(TRAY_COLS):
            x_mm = tray_x_min + edge_x + (col * (slot_width + gap_x)) + slot_width / 2
            y_mm = tray_y_min + edge_y + (row * (slot_height + gap_y)) + slot_height / 2  # Changed: count down from top
            
            grid_row.append({
                "row": row,
                "col": col,
                "x_mm": float(x_mm),
                "y_mm": float(y_mm),
                "width_mm": slot_width,
                "height_mm": slot_height
            })
        grid.append(grid_row)
    
    return grid

def calculate_tray_boundary(grid, spacing):
    """Calculate tray boundary from grid."""
    all_x = [slot['x_mm'] for row in grid for slot in row]
    all_y = [slot['y_mm'] for row in grid for slot in row]
    
    slot_width = grid[0][0]['width_mm']
    slot_height = grid[0][0]['height_mm']
    edge_x = spacing['edge_x_mm']
    edge_y = spacing['edge_y_mm']
    
    return {
        "x_min": float(min(all_x) - slot_width/2 - edge_x),
        "x_max": float(max(all_x) + slot_width/2 + edge_x),
        "y_min": float(min(all_y) - slot_height/2 - edge_y),
        "y_max": float(max(all_y) + slot_height/2 + edge_y)
    }

# ===========================
# STEP 5: SLOT OFFSET
# ===========================

def apply_slot_offset(grid, offset_x):
    """Apply X offset to all slots."""
    for row in grid:
        for slot in row:
            slot['placement_x'] = slot['x_mm'] + offset_x
            slot['placement_y'] = slot['y_mm']
    return grid

# ===========================
# MOUSE CALLBACK
# ===========================

def mouse_callback(event, x, y, flags, param):
    """Handle mouse clicks for all calibration steps."""
    global points, frame_display, base_frame, calibration_step
    global slot_measurement, tray_measurement, grid_data, tray_boundary, pickup_area, offset_x
    
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        print(f"\n[Click {len(points)}] Point at ({x}, {y})")
        
        # Update visual based on current step
        if calibration_step == 1:
            # Step 1: Slot measurement
            frame_display = draw_slot_measurement(base_frame.copy(), points, H, H_inv)
            
            if len(points) == 2:
                slot_measurement = process_slot_measurement(points[0], points[1], H)
                print(f"\n[Step 1 Complete] Slot size: {slot_measurement['width_mm']:.1f} × {slot_measurement['height_mm']:.1f} mm")
                print("Press ENTER to continue to Step 2 (Tray area)")
        
        elif calibration_step == 2:
            # Step 2: Tray area (4 corners)
            frame_display = draw_area_measurement(base_frame.copy(), points, H, H_inv, "TRAY")
            
            if len(points) == 4:
                tray_boundary = process_4point_area(points, H)
                print(f"\n[Step 2 Complete] Tray area defined")
                print(f"  X: {tray_boundary['x_min']:.1f} to {tray_boundary['x_max']:.1f} mm")
                print(f"  Y: {tray_boundary['y_min']:.1f} to {tray_boundary['y_max']:.1f} mm")
                print("Press ENTER to continue to Step 3 (Grid calculation)")
        
        elif calibration_step == 3:
            # Step 3: Pickup area (2 clicks on left edge)
            frame_display = draw_pickup_2point(base_frame.copy(), points, tray_boundary, H, H_inv)
            
            if len(points) == 2:
                pickup_area = process_pickup_2point(points, tray_boundary, H)
                print(f"\n[Step 3 Complete] Pickup area defined")
                print(f"  X: {pickup_area['x_min']:.1f} to {pickup_area['x_max']:.1f} mm")
                print(f"  Y: {pickup_area['y_min']:.1f} to {pickup_area['y_max']:.1f} mm")
                print("Press ENTER to continue to Step 4 (Grid spacing)")
        
        elif calibration_step == 5:
            # Step 5: Offset calibration
            if len(points) == 1:
                reference_slot = grid_data['grid'][0][0]
                click_mm = transform_point(points[0], H)
                offset_x = click_mm[0] - reference_slot['x_mm']
                
                frame_display = draw_offset_calibration(base_frame.copy(), reference_slot, 
                                                        click_mm, offset_x, H_inv)
                
                print(f"\n[Step 5 Complete] X offset: {offset_x:+.1f} mm")
                print("Press ENTER to save all calibrations")

# ===========================
# VISUALIZATION
# ===========================

def draw_slot_measurement(frame, points, H, H_inv):
    """Draw slot measurement visual (Step 1)."""
    vis_frame = frame.copy()
    
    # Draw points
    for i, pt in enumerate(points):
        cv2.circle(vis_frame, tuple(pt), 8, (0, 255, 0), -1)
        cv2.putText(vis_frame, f"P{i+1}", (pt[0] + 10, pt[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Draw rectangle if 2 points
    if len(points) == 2:
        p1_mm = transform_point(points[0], H)
        p2_mm = transform_point(points[1], H)
        
        # Create rectangle corners in mm
        x_min, x_max = min(p1_mm[0], p2_mm[0]), max(p1_mm[0], p2_mm[0])
        y_min, y_max = min(p1_mm[1], p2_mm[1]), max(p1_mm[1], p2_mm[1])
        
        corners_mm = [
            [x_min, y_min], [x_max, y_min],
            [x_max, y_max], [x_min, y_max]
        ]
        
        corners_px = []
        for corner in corners_mm:
            c_array = np.array([[corner]], dtype=np.float32)
            c_px = cv2.perspectiveTransform(c_array, H_inv).reshape(-1, 2)[0]
            corners_px.append(c_px.astype(int))
        
        cv2.polylines(vis_frame, [np.array(corners_px)], True, (0, 255, 255), 3)
        
        # Draw dimensions
        width = abs(p2_mm[0] - p1_mm[0])
        height = abs(p2_mm[1] - p1_mm[1])
        center = ((corners_px[0] + corners_px[2]) // 2).astype(int)
        cv2.putText(vis_frame, f"Slot: {width:.1f} x {height:.1f} mm", 
                   tuple(center), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    return vis_frame

def draw_area_measurement(frame, points, H, H_inv, label):
    """Draw 4-point area measurement visual."""
    vis_frame = frame.copy()
    
    # Draw points
    for i, pt in enumerate(points):
        color = (0, 255, 255) if label == "PICKUP" else (255, 0, 255)
        cv2.circle(vis_frame, tuple(pt), 8, color, -1)
        cv2.putText(vis_frame, f"P{i+1}", (pt[0] + 10, pt[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Draw lines between points
    if len(points) >= 2:
        color = (0, 255, 255) if label == "PICKUP" else (255, 0, 255)
        for i in range(len(points)):
            pt1 = tuple(points[i])
            pt2 = tuple(points[(i+1) % len(points)])
            cv2.line(vis_frame, pt1, pt2, color, 2)
    
    # Draw filled polygon if 4 points
    if len(points) == 4:
        # Transform to mm and get boundaries
        points_mm = [transform_point(pt, H) for pt in points]
        all_x = [pt[0] for pt in points_mm]
        all_y = [pt[1] for pt in points_mm]
        
        width = max(all_x) - min(all_x)
        height = max(all_y) - min(all_y)
        
        center = (int(np.mean([p[0] for p in points])), int(np.mean([p[1] for p in points])))
        color = (0, 255, 255) if label == "PICKUP" else (255, 0, 255)
        cv2.putText(vis_frame, f"{label}: {width:.1f} x {height:.1f} mm", 
                   center, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    return vis_frame

def draw_pickup_2point(frame, points, tray_boundary, H, H_inv):
    """Draw 2-point pickup area (left edge only) with tray Y boundaries."""
    vis_frame = frame.copy()
    
    # Draw tray area first (for reference)
    tray_corners_mm = [
        [tray_boundary['x_min'], tray_boundary['y_min']],
        [tray_boundary['x_max'], tray_boundary['y_min']],
        [tray_boundary['x_max'], tray_boundary['y_max']],
        [tray_boundary['x_min'], tray_boundary['y_max']]
    ]
    
    tray_px = []
    for corner in tray_corners_mm:
        c_array = np.array([[corner]], dtype=np.float32)
        c_px = cv2.perspectiveTransform(c_array, H_inv).reshape(-1, 2)[0]
        tray_px.append(c_px.astype(int))
    
    cv2.polylines(vis_frame, [np.array(tray_px)], True, (255, 0, 255), 2)
    cv2.putText(vis_frame, "TRAY", tuple(tray_px[0] + [10, 30]),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
    
    # Draw clicked points
    for i, pt in enumerate(points):
        cv2.circle(vis_frame, tuple(pt), 8, (0, 255, 255), -1)
        cv2.putText(vis_frame, f"P{i+1}", (pt[0] + 10, pt[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    # Draw pickup area if 2 points
    if len(points) == 2:
        points_mm = [transform_point(pt, H) for pt in points]
        all_x = [pt[0] for pt in points_mm]
        
        x_min = min(all_x)
        x_max = tray_boundary['x_min']  # Share right edge with tray
        
        # Use TRAY Y boundaries (same height)
        y_min = tray_boundary['y_min']
        y_max = tray_boundary['y_max']
        
        pickup_corners_mm = [
            [x_min, y_min], [x_max, y_min],
            [x_max, y_max], [x_min, y_max]
        ]
        
        pickup_px = []
        for corner in pickup_corners_mm:
            c_array = np.array([[corner]], dtype=np.float32)
            c_px = cv2.perspectiveTransform(c_array, H_inv).reshape(-1, 2)[0]
            pickup_px.append(c_px.astype(int))
        
        cv2.polylines(vis_frame, [np.array(pickup_px)], True, (0, 255, 255), 3)
        cv2.putText(vis_frame, "PICKUP", tuple(pickup_px[0] + [10, 30]),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        width = x_max - x_min
        height = y_max - y_min
        center_x = int((pickup_px[0][0] + pickup_px[2][0]) / 2)
        center_y = int((pickup_px[0][1] + pickup_px[2][1]) / 2)
        cv2.putText(vis_frame, f"{width:.1f} x {height:.1f} mm", 
                   (center_x, center_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    return vis_frame

def draw_grid_preview(frame, grid, H_inv):
    """Draw grid preview for spacing adjustment."""
    vis_frame = frame.copy()
    
    for row in grid:
        for slot in row:
            # Transform slot center to pixel
            center_mm = np.array([[[slot['x_mm'], slot['y_mm']]]], dtype=np.float32)
            center_px = cv2.perspectiveTransform(center_mm, H_inv).reshape(-1, 2)[0].astype(int)
            
            # Draw slot circle
            cv2.circle(vis_frame, tuple(center_px), 8, (255, 0, 0), -1)
            
            # Draw slot boundary (approximate)
            w_half = slot['width_mm'] / 2
            h_half = slot['height_mm'] / 2
            
            corners_mm = [
                [slot['x_mm'] - w_half, slot['y_mm'] - h_half],
                [slot['x_mm'] + w_half, slot['y_mm'] - h_half],
                [slot['x_mm'] + w_half, slot['y_mm'] + h_half],
                [slot['x_mm'] - w_half, slot['y_mm'] + h_half]
            ]
            
            corners_px = []
            for corner in corners_mm:
                corner_array = np.array([[corner]], dtype=np.float32)
                corner_px = cv2.perspectiveTransform(corner_array, H_inv).reshape(-1, 2)[0]
                corners_px.append(corner_px.astype(int))
            
            cv2.polylines(vis_frame, [np.array(corners_px)], True, (0, 255, 0), 1)
            
            # Draw label
            label = f"[{slot['row']},{slot['col']}]"
            cv2.putText(vis_frame, label, tuple(center_px + [10, 5]),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)
    
    return vis_frame

def draw_offset_calibration(frame, reference_slot, click_mm, offset_x, H_inv):
    """Draw offset calibration visual (Step 5)."""
    vis_frame = frame.copy()
    
    # Draw slot boundary
    w_half = reference_slot['width_mm'] / 2
    h_half = reference_slot['height_mm'] / 2
    
    corners_mm = [
        [reference_slot['x_mm'] - w_half, reference_slot['y_mm'] - h_half],
        [reference_slot['x_mm'] + w_half, reference_slot['y_mm'] - h_half],
        [reference_slot['x_mm'] + w_half, reference_slot['y_mm'] + h_half],
        [reference_slot['x_mm'] - w_half, reference_slot['y_mm'] + h_half]
    ]
    
    corners_px = []
    for corner in corners_mm:
        c_array = np.array([[corner]], dtype=np.float32)
        c_px = cv2.perspectiveTransform(c_array, H_inv).reshape(-1, 2)[0]
        corners_px.append(c_px.astype(int))
    
    cv2.polylines(vis_frame, [np.array(corners_px)], True, (255, 255, 0), 2)
    
    # Draw slot center
    center_mm = np.array([[[reference_slot['x_mm'], reference_slot['y_mm']]]], dtype=np.float32)
    center_px = cv2.perspectiveTransform(center_mm, H_inv).reshape(-1, 2)[0].astype(int)
    
    cv2.circle(vis_frame, tuple(center_px), 10, (0, 0, 255), 2)
    cv2.putText(vis_frame, "CENTER", tuple(center_px + [15, -15]),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    # Draw placement point
    placement_mm = np.array([[[click_mm[0], click_mm[1]]]], dtype=np.float32)
    placement_px = cv2.perspectiveTransform(placement_mm, H_inv).reshape(-1, 2)[0].astype(int)
    
    cv2.circle(vis_frame, tuple(placement_px), 10, (0, 255, 0), -1)
    cv2.putText(vis_frame, "PLACEMENT", tuple(placement_px + [15, 5]),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Draw offset line
    cv2.line(vis_frame, tuple(center_px), tuple(placement_px), (255, 0, 255), 2)
    
    mid = ((center_px + placement_px) // 2).astype(int)
    cv2.putText(vis_frame, f"X offset: {offset_x:+.1f}mm", tuple(mid + [10, -10]),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    
    return vis_frame

def draw_offset_preview(frame, reference_slot, H_inv):
    """Draw reference slot for offset calibration."""
    vis_frame = frame.copy()
    
    # Draw slot center
    center_mm = np.array([[[reference_slot['x_mm'], reference_slot['y_mm']]]], dtype=np.float32)
    center_px = cv2.perspectiveTransform(center_mm, H_inv).reshape(-1, 2)[0].astype(int)
    
    # Draw slot boundary
    w_half = reference_slot['width_mm'] / 2
    h_half = reference_slot['height_mm'] / 2
    
    corners_mm = [
        [reference_slot['x_mm'] - w_half, reference_slot['y_mm'] - h_half],
        [reference_slot['x_mm'] + w_half, reference_slot['y_mm'] - h_half],
        [reference_slot['x_mm'] + w_half, reference_slot['y_mm'] + h_half],
        [reference_slot['x_mm'] - w_half, reference_slot['y_mm'] + h_half]
    ]
    
    corners_px = []
    for corner in corners_mm:
        corner_array = np.array([[corner]], dtype=np.float32)
        corner_px = cv2.perspectiveTransform(corner_array, H_inv).reshape(-1, 2)[0]
        corners_px.append(corner_px.astype(int))
    
    cv2.polylines(vis_frame, [np.array(corners_px)], True, (255, 255, 0), 2)
    
    # Draw center marker
    cv2.circle(vis_frame, tuple(center_px), 10, (0, 0, 255), 2)
    cv2.putText(vis_frame, "SLOT CENTER (R0C0)", tuple(center_px + [15, -15]),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    return vis_frame

def draw_step_info(frame, step):
    """Draw current step instructions."""
    instructions = {
        1: "STEP 1: Click 2 corners of ONE slot (opposite corners)",
        2: "STEP 2: Click 4 corners of TRAY area (TL, TR, BR, BL)",
        3: "STEP 3: Click 2 points on LEFT edge of pickup (height matches tray)",
        4: "STEP 4: Adjust spacing - q/a:edge_x w/s:gap_x e/d:edge_y i/k:gap_y",
        5: "STEP 5: Click where robot should PLACE module in slot [0,0]"
    }
    
    cv2.rectangle(frame, (5, 5), (1000, 70), (0, 0, 0), -1)
    cv2.putText(frame, instructions[step], (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, "Press ENTER when done | 'l' to reset | ESC to quit", (10, 55),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

# ===========================
# SAVE
# ===========================

def save_all_calibrations(grid_data, pickup_area, tray_boundary):
    """Save all calibration data to one file."""
    calibration_data = {
        "grid": grid_data['grid'],
        "spacing": grid_data['spacing'],
        "rows": grid_data['rows'],
        "cols": grid_data['cols'],
        "pickup_area": pickup_area,
        "tray_area": tray_boundary,
        "note": "Complete calibration: grid, spacing, areas, and placement offsets"
    }
    
    calibration_file = get_file_path("calibration.json")
    with open(calibration_file, "w") as f:
        json.dump(calibration_data, f, indent=2)
    
    print(f"\n[Saved] {calibration_file}")
    print(f"  - Grid: {calibration_data['rows']} rows × {calibration_data['cols']} cols")
    print(f"  - Pickup area: defined")
    print(f"  - Tray area: defined")
    print(f"  - Placement offsets: applied")
    print("\n✅ All calibrations complete!")

# ===========================
# MAIN
# ===========================

def main():
    """Complete calibration workflow."""
    global calibration_step, points, frame_display, base_frame, H, H_inv
    global slot_measurement, tray_measurement, grid_data, tray_boundary
    
    print("\n" + "="*60)
    print("COMPLETE CALIBRATION TOOL")
    print("="*60)
    print("This will guide you through all calibrations:")
    print("  Step 1: Measure one slot (2 clicks)")
    print("  Step 2: Define tray area (4 clicks - full boundary)")
    print("  Step 3: Define pickup left edge (2 clicks, Y from tray)")
    print("  Step 4: Adjust grid spacing")
    print("  Step 5: Set slot placement offset")
    print("="*60 + "\n")
    
    # Load homography
    H = load_homography()
    if H is None:
        print("[ERROR] Run calibration first to create homography_auto.pkl")
        return
    H_inv = np.linalg.inv(H)
    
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
    
    # Capture frame
    image = cam.GetNextImage(1000)
    base_frame = convert_pyspin_image_to_cv2(image)
    image.Release()
    
    if base_frame is None:
        print("[ERROR] Failed to capture")
        cam.EndAcquisition()
        cam.DeInit()
        del cam
        cam_list.Clear()
        system.ReleaseInstance()
        return
    
    frame_display = base_frame.copy()
    
    # Setup window
    window_name = "Complete Calibration Tool"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 960)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    # Spacing variables for step 3
    edge_x = 14.1
    gap_x = 14.1
    edge_y = 3.6
    gap_y = 3.6
    
    try:
        while True:
            display = frame_display.copy()
            draw_step_info(display, calibration_step)
            cv2.imshow(window_name, display)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC
                break
            
            elif key == ord('l') or key == ord('L'):
                # Reset current step
                points = []
                frame_display = base_frame.copy()
                print(f"\n[Reset] Step {calibration_step} reset")
            
            elif key == 13:  # ENTER
                if calibration_step == 1 and slot_measurement:
                    calibration_step = 2
                    points = []
                    frame_display = base_frame.copy()
                    print("\n=== STEP 2: Click 4 Corners of Tray Area ===")
                    print("Click 4 corners: TL → TR → BR → BL")
                
                elif calibration_step == 2 and tray_boundary:
                    calibration_step = 3
                    points = []
                    frame_display = base_frame.copy()
                    print("\n=== STEP 3: Define Pickup Left Edge ===")
                    print("Click 2 points on left side (height will match tray automatically)")
                
                elif calibration_step == 3 and pickup_area:
                    calibration_step = 4
                    print("\n=== STEP 4: Adjust Grid Spacing ===")
                    print("Use keyboard to adjust:")
                    print("  q/a - edge_x | w/s - gap_x | e/d - edge_y | i/k - gap_y")
                    print(f"Current: edge_x={edge_x:.1f} gap_x={gap_x:.1f} edge_y={edge_y:.1f} gap_y={gap_y:.1f}")
                    print("Press ENTER when spacing looks good")
                    
                    # Create initial grid preview
                    preview_grid = calculate_grid_with_spacing(slot_measurement, tray_boundary, 
                                                               edge_x, gap_x, edge_y, gap_y)
                    frame_display = draw_grid_preview(base_frame.copy(), preview_grid, H_inv)
                
                elif calibration_step == 4:
                    # Create grid
                    grid = calculate_grid_with_spacing(slot_measurement, tray_boundary, 
                                                       edge_x, gap_x, edge_y, gap_y)
                    spacing = {"edge_x_mm": edge_x, "gap_x_mm": gap_x, 
                              "edge_y_mm": edge_y, "gap_y_mm": gap_y}
                    grid_data = {"grid": grid, "spacing": spacing, "rows": TRAY_ROWS, "cols": TRAY_COLS}
                    
                    calibration_step = 5
                    points = []
                    
                    # Show reference slot for offset calibration
                    preview_grid = grid_data['grid']
                    frame_display = draw_offset_preview(base_frame.copy(), preview_grid[0][0], H_inv)
                    print("\n=== STEP 5: Set Slot Placement Offset ===")
                    print("Click where robot should place module in slot [0,0]")
                
                elif calibration_step == 5 and len(points) == 1:
                    # Apply offset and save
                    grid_data['grid'] = apply_slot_offset(grid_data['grid'], offset_x)
                    save_all_calibrations(grid_data, pickup_area, tray_boundary)
                    print("\nPress ESC to quit")
            
            # Step 4 keyboard controls
            elif calibration_step == 4:
                updated = False
                if key == ord('q') or key == ord('Q'):
                    edge_x += 1
                    updated = True
                    print(f"edge_x = {edge_x:.1f}")
                elif key == ord('a') or key == ord('A'):
                    edge_x = max(0, edge_x - 1)
                    updated = True
                    print(f"edge_x = {edge_x:.1f}")
                elif key == ord('w') or key == ord('W'):
                    gap_x += 1
                    updated = True
                    print(f"gap_x = {gap_x:.1f}")
                elif key == ord('s') or key == ord('S'):
                    gap_x = max(0, gap_x - 1)
                    updated = True
                    print(f"gap_x = {gap_x:.1f}")
                elif key == ord('e') or key == ord('E'):
                    edge_y += 1
                    updated = True
                    print(f"edge_y = {edge_y:.1f}")
                elif key == ord('d') or key == ord('D'):
                    edge_y = max(0, edge_y - 1)
                    updated = True
                    print(f"edge_y = {edge_y:.1f}")
                elif key == ord('i') or key == ord('I'):
                    gap_y += 1
                    updated = True
                    print(f"gap_y = {gap_y:.1f}")
                elif key == ord('k') or key == ord('K'):
                    gap_y = max(0, gap_y - 1)
                    updated = True
                    print(f"gap_y = {gap_y:.1f}")
                
                # Redraw grid preview when spacing changes
                if updated:
                    preview_grid = calculate_grid_with_spacing(slot_measurement, tray_boundary, 
                                                               edge_x, gap_x, edge_y, gap_y)
                    frame_display = draw_grid_preview(base_frame.copy(), preview_grid, H_inv)
    
    finally:
        cam.EndAcquisition()
        cam.DeInit()
        del cam
        cam_list.Clear()
        system.ReleaseInstance()
        cv2.destroyAllWindows()
        print("\n[Done]\n")


if __name__ == "__main__":
    main()