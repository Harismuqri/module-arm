"""
SIMPLIFIED Homography Calibration: Detection → Robot Coordinates
Shows LIVE camera view with detection coordinates - you only enter robot coordinates!
"""

import cv2
import numpy as np
import pickle
import os
import json
import PySpin

def get_file_path(filename):
    """Get absolute path for file in script directory."""
    if not os.path.isabs(filename):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(base_dir, filename)
    return filename

# File paths
HOMOGRAPHY_AUTO = get_file_path("homography.pkl")
HOMOGRAPHY_DET_TO_ROBOT = get_file_path("homography_det_to_robot.pkl")
CALIBRATION_DATA = get_file_path("homography_calibration_points.json")

def convert_pyspin_image_to_cv2(image):
    """Convert PySpin image to OpenCV format."""
    if not image.IsValid():
        return None
    img_array = image.GetNDArray()
    if len(img_array.shape) == 2:
        return cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
    return img_array

def load_homography_auto():
    """Load camera pixel to detection mm homography."""
    try:
        with open(HOMOGRAPHY_AUTO, 'rb') as f:
            H = pickle.load(f)
        print(f"[Camera] ✅ Loaded homography: {HOMOGRAPHY_AUTO}")
        return H
    except FileNotFoundError:
        print(f"[Camera] ❌ ERROR: {HOMOGRAPHY_AUTO} not found!")
        print("[Camera] Run calibrate-camera-simple.py first!")
        return None

def pixel_to_detection(px, py, H):
    """Transform pixel coordinates to detection mm coordinates."""
    if H is None:
        return None, None
    pt = np.array([[[px, py]]], dtype=np.float32)
    det = cv2.perspectiveTransform(pt, H).reshape(-1, 2)[0]
    return float(det[0]), float(det[1])

def main():
    """Interactive homography calibration with live camera view."""
    print("\n" + "="*70)
    print("SIMPLIFIED HOMOGRAPHY CALIBRATION")
    print("="*70)
    print("\nYou will:")
    print("  1. Click on camera view where you want to calibrate")
    print("  2. See detection coordinates displayed automatically")
    print("  3. Jog robot to that position")
    print("  4. Enter ONLY robot coordinates")
    print("\nMuch easier! Let's go!")
    print("="*70 + "\n")
    
    # Load camera-to-detection homography
    H_cam = load_homography_auto()
    if H_cam is None:
        return
    
    # Calculate inverse for visualization
    H_cam_inv = np.linalg.inv(H_cam)
    
    # Initialize camera
    print("\n[Camera] Initializing...")
    system = PySpin.System.GetInstance()
    cam_list = system.GetCameras()
    
    if cam_list.GetSize() == 0:
        print("[Camera] ❌ No camera found!")
        cam_list.Clear()
        system.ReleaseInstance()
        return
    
    cam = cam_list[0]
    cam.Init()
    cam.BeginAcquisition()
    print("[Camera] ✅ Ready!\n")
    
    # Calibration state
    calibration_points = []
    current_click = None
    window_name = "Homography Calibration - Click to Select Points"
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal current_click
        if event == cv2.EVENT_LBUTTONDOWN:
            current_click = (x, y)
    
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    print("="*70)
    print("INSTRUCTIONS:")
    print("="*70)
    print("1. CLICK on camera view where you want robot to go")
    print("2. Detection coordinates will show automatically")
    print("3. JOG robot to that position manually")
    print("4. Press SPACE and enter robot coordinates")
    print("5. Repeat for 4-6 points (corners + center recommended)")
    print("\nPress 'q' to finish and calculate homography")
    print("="*70 + "\n")
    
    try:
        while True:
            # Capture frame
            image = cam.GetNextImage(1000)
            frame = convert_pyspin_image_to_cv2(image)
            image.Release()
            
            if frame is None:
                continue
            
            display = frame.copy()
            
            # Draw existing calibration points
            for i, pt in enumerate(calibration_points):
                px, py = pt['pixel_x'], pt['pixel_y']
                cv2.circle(display, (int(px), int(py)), 10, (0, 255, 0), -1)
                cv2.putText(display, f"P{i+1}", (int(px)+15, int(py)-15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Show current click position
            if current_click:
                px, py = current_click
                det_x, det_y = pixel_to_detection(px, py, H_cam)
                
                # Draw crosshair
                cv2.drawMarker(display, current_click, (0, 255, 255), 
                              cv2.MARKER_CROSS, 30, 3)
                
                # Show detection coordinates
                cv2.rectangle(display, (10, 10), (450, 120), (0, 0, 0), -1)
                cv2.rectangle(display, (10, 10), (450, 120), (0, 255, 255), 3)
                
                cv2.putText(display, f"Selected Point:", (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(display, f"Detection: ({det_x:.1f}, {det_y:.1f}) mm", (20, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display, "Press SPACE to enter robot position", (20, 100),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Show instructions
            info_y = display.shape[0] - 80
            cv2.rectangle(display, (10, info_y), (650, display.shape[0]-10), (0, 0, 0), -1)
            cv2.putText(display, f"Points collected: {len(calibration_points)}/4 minimum", 
                       (20, info_y+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(display, "CLICK to select | SPACE to confirm | Q to finish", 
                       (20, info_y+50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF
            
            # Space - confirm current click and get robot position
            if key == ord(' ') and current_click:
                px, py = current_click
                det_x, det_y = pixel_to_detection(px, py, H_cam)
                
                print(f"\n--- Point {len(calibration_points)+1} ---")
                print(f"Detection coordinates: ({det_x:.1f}, {det_y:.1f}) mm")
                print("Now JOG robot to this position...")
                
                while True:
                    try:
                        robot_x = float(input("Robot X (mm): "))
                        robot_y = float(input("Robot Y (mm): "))
                        break
                    except ValueError:
                        print("Invalid input. Please enter numbers.")
                
                calibration_points.append({
                    'pixel_x': float(px),
                    'pixel_y': float(py),
                    'det_x': det_x,
                    'det_y': det_y,
                    'robot_x': robot_x,
                    'robot_y': robot_y
                })
                
                print(f"✓ Point {len(calibration_points)} recorded!")
                print(f"  Detection: ({det_x:.1f}, {det_y:.1f})")
                print(f"  Robot:     ({robot_x:.1f}, {robot_y:.1f})")
                
                current_click = None
            
            # Q - finish calibration
            elif key == ord('q') or key == ord('Q'):
                if len(calibration_points) < 4:
                    print(f"\n⚠️  Need at least 4 points! Currently have {len(calibration_points)}")
                    continue
                break
    
    finally:
        cam.EndAcquisition()
        cam.DeInit()
        del cam
        cam_list.Clear()
        system.ReleaseInstance()
        cv2.destroyAllWindows()
    
    # Calculate homography
    print("\n" + "="*70)
    print("CALCULATING HOMOGRAPHY")
    print("="*70)
    
    det_points = np.array([[pt['det_x'], pt['det_y']] for pt in calibration_points], dtype=np.float32)
    robot_points = np.array([[pt['robot_x'], pt['robot_y']] for pt in calibration_points], dtype=np.float32)
    
    H, status = cv2.findHomography(det_points, robot_points, method=0)
    
    if H is None:
        print("\n❌ ERROR: Failed to calculate homography!")
        return
    
    print("\n✓ Homography matrix calculated!")
    
    # Save homography
    with open(HOMOGRAPHY_DET_TO_ROBOT, 'wb') as f:
        pickle.dump(H, f)
    print(f"✅ Saved to: {HOMOGRAPHY_DET_TO_ROBOT}")
    
    # Save calibration points
    with open(CALIBRATION_DATA, 'w') as f:
        json.dump({'points': calibration_points}, f, indent=2)
    print(f"✅ Saved calibration data: {CALIBRATION_DATA}")
    
    # Verify
    print("\n" + "="*70)
    print("VERIFICATION")
    print("="*70)
    print(f"{'Detection':<25} → {'Robot (actual)':<25} → {'Robot (calc)':<25} → {'Error':<10}")
    print("-" * 70)
    
    max_error = 0
    for i, pt in enumerate(calibration_points):
        det = np.array([[[pt['det_x'], pt['det_y']]]], dtype=np.float32)
        calc = cv2.perspectiveTransform(det, H).reshape(-1, 2)[0]
        
        error = np.sqrt((calc[0] - pt['robot_x'])**2 + (calc[1] - pt['robot_y'])**2)
        max_error = max(max_error, error)
        
        print(f"P{i+1}: "
              f"({pt['det_x']:7.1f}, {pt['det_y']:7.1f}) → "
              f"({pt['robot_x']:7.1f}, {pt['robot_y']:7.1f}) → "
              f"({calc[0]:7.1f}, {calc[1]:7.1f}) → "
              f"{error:6.2f} mm")
    
    print("-" * 70)
    print(f"Maximum error: {max_error:.2f} mm")
    
    if max_error < 5.0:
        print("\n✅ EXCELLENT! Error < 5mm")
    elif max_error < 10.0:
        print("\n✓ GOOD! Error < 10mm")
    else:
        print(f"\n⚠️  WARNING! Error = {max_error:.2f}mm")
    
    print("\n" + "="*70)
    print("CALIBRATION COMPLETE!")
    print("="*70)
    print("\nRobot controller will automatically use this homography!")
    print("No camera offset needed anymore! 🎯")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()