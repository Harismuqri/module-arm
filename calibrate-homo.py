"""
Simple Manual Camera Calibration
Works exactly like vision-system-final.py (proven to work)
"""

import cv2
import numpy as np
import pickle
import os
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
HOMOGRAPHY_FILE = get_file_path("homography.pkl")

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
# CALIBRATION FUNCTIONS
# ===========================

def calculate_homography(pixel_points, robot_points):
    """Calculate homography from 4 point pairs."""
    src_pts = np.array(pixel_points, dtype=np.float32)
    dst_pts = np.array(robot_points, dtype=np.float32)
    H, status = cv2.findHomography(src_pts, dst_pts)
    return H

def auto_calculate_corners(tr_robot, bl_robot):
    """Auto-calculate BR and TL from TR and BL."""
    tr_x, tr_y = tr_robot
    bl_x, bl_y = bl_robot
    br = [bl_x, tr_y]
    tl = [tr_x, bl_y]
    return [tr_robot, bl_robot, br, tl]

# ===========================
# MAIN
# ===========================

def main():
    """Simple calibration tool."""
    print("\n" + "="*60)
    print("CAMERA CALIBRATION - SIMPLE VERSION")
    print("="*60)
    print("Step 1: Jog robot to TOP-RIGHT, enter coordinates, click gripper")
    print("Step 2: Jog robot to BOTTOM-LEFT, enter coordinates, click gripper")
    print("Step 3: Press 's' to save")
    print("="*60 + "\n")
    
    # Get robot coordinates first
    print("=== TOP-RIGHT Corner ===")
    input("Jog arm to TOP-RIGHT corner, then press ENTER...")
    tr_x = float(input("Enter X (mm): "))
    tr_y = float(input("Enter Y (mm): "))
    
    print("\n=== BOTTOM-LEFT Corner ===")
    input("Jog arm to BOTTOM-LEFT corner, then press ENTER...")
    bl_x = float(input("Enter X (mm): "))
    bl_y = float(input("Enter Y (mm): "))
    
    print(f"\nRobot coords: TR=({tr_x}, {tr_y}), BL=({bl_x}, {bl_y})")
    
    # Calculate 4 corners
    robot_coords = auto_calculate_corners([tr_x, tr_y], [bl_x, bl_y])
    print(f"Auto-calculated: BR=({robot_coords[2][0]}, {robot_coords[2][1]}), TL=({robot_coords[3][0]}, {robot_coords[3][1]})")
    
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
    print("\n[Camera] Started - Now click on gripper positions...")
    
    window_name = "Camera Calibration"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 960)
    
    # Store clicked points
    pixel_points = []
    current_step = 0
    labels = ["TR", "BL"]
    
    def mouse_click(event, x, y, flags, param):
        nonlocal pixel_points, current_step
        if event == cv2.EVENT_LBUTTONDOWN and current_step < 2:
            pixel_points.append([x, y])
            print(f"[Click {current_step+1}/2] {labels[current_step]} at pixel ({x}, {y})")
            current_step += 1
    
    cv2.setMouseCallback(window_name, mouse_click)
    
    try:
        print("\n[Waiting] Click on gripper at TOP-RIGHT position...")
        
        while True:
            # Capture and display (exactly like vision system)
            image = cam.GetNextImage(1000)
            
            if not image.IsIncomplete():
                frame = convert_pyspin_image_to_cv2(image)
                
                if frame is not None:
                    display = frame.copy()
                    
                    # Draw clicked points
                    for i, pt in enumerate(pixel_points):
                        cv2.circle(display, tuple(pt), 10, (0, 255, 0), -1)
                        cv2.putText(display, labels[i], (pt[0] + 15, pt[1] - 15),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    
                    # Instructions
                    if len(pixel_points) == 0:
                        text = "Click on gripper (TOP-RIGHT)"
                    elif len(pixel_points) == 1:
                        text = "Click on gripper (BOTTOM-LEFT)"
                    else:
                        text = "Press 's' to save, 'r' to reset, ESC to quit"
                    
                    cv2.putText(display, text, (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    
                    cv2.imshow(window_name, display)
            
            image.Release()
            
            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC
                print("\n[Cancelled]")
                break
            
            elif key == ord('r') or key == ord('R'):
                pixel_points = []
                current_step = 0
                print("\n[Reset] Click again")
            
            elif key == ord('s') or key == ord('S'):
                if len(pixel_points) == 2:
                    # Auto-calculate pixel BR and TL
                    tr_px, bl_px = pixel_points
                    br_px = [bl_px[0], tr_px[1]]
                    tl_px = [tr_px[0], bl_px[1]]
                    pixel_4_corners = [tr_px, bl_px, br_px, tl_px]
                    
                    # Calculate homography
                    H = calculate_homography(pixel_4_corners, robot_coords)
                    
                    # Save
                    with open(HOMOGRAPHY_FILE, "wb") as f:
                        pickle.dump(H, f)
                    
                    print(f"\n[Saved] ✅ {HOMOGRAPHY_FILE}")
                    print("\n[4 Corners]:")
                    for i, (label, px, robot) in enumerate(zip(["TR", "BL", "BR", "TL"], pixel_4_corners, robot_coords)):
                        print(f"  {label}: Pixel ({px[0]}, {px[1]}) → Robot ({robot[0]:.1f}, {robot[1]:.1f})")
                    print("\nCalibration complete! Press ESC to quit")
                else:
                    print("\n[Error] Need 2 clicks")
    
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