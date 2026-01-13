"""
module-robotv3.py
xArm Robot Controller for Module Pick-and-Place
Integrates with vision-system-final.py
Reads pickup modules and tray grid from shared memory
Uses placement coordinates (with offset) for accurate placement
Requires homography transformation from vision to robot coordinates
"""

import json
import time
import os
import struct
import pickle
from multiprocessing import shared_memory
from xarm.wrapper import XArmAPI
import numpy as np
import cv2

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

CONFIG_FILE = get_file_path("config.json")

def load_config():
    """Load configuration from JSON file."""
    try:
        with open(CONFIG_FILE, "r") as f:
            config = json.load(f)
            print(f"[Config] ✅ Loaded from {CONFIG_FILE}")
            return config
    except Exception as e:
        print(f"[Config] ❌ Failed to load: {e}")
        return get_default_config()

def get_default_config():
    """Default configuration."""
    return {
        "robot_ip": "192.168.1.151",
        "tcp_speed": 300,
        "tcp_acc": 1000,
        "angle_speed": 20,
        "angle_acc": 500,
        "pick_place": {
            "safe_height": 150,
            "pick_height": 30,
            "place_height": 30
        }
    }

CONFIG = load_config()

# ===========================
# HOMOGRAPHY TRANSFORMATION (REQUIRED!)
# ===========================

def load_homography():
    """
    Load homography matrix for vision → robot coordinate transformation.
    This is REQUIRED because vision and robot use different coordinate systems!
    """
    homography_file = get_file_path("homography_det_to_robot.pkl")
    
    try:
        with open(homography_file, 'rb') as f:
            H = pickle.load(f)
        print(f"[Homography] ✅ Loaded: {homography_file}")
        print(f"[Homography] Vision coordinates → Robot coordinates")
        return H
    except FileNotFoundError:
        print(f"[Homography] ❌ ERROR: {homography_file} not found!")
        print(f"[Homography] Run 'calibrate-homography-live.py' to create it")
        print(f"[Homography] Robot will pick at WRONG locations without this!")
        return None

def transform_vision_to_robot(x, y, H):
    """
    Transform vision coordinates to robot coordinates.
    CRITICAL: Vision and robot have different coordinate systems!
    
    Args:
        x, y: Vision coordinates (mm from vision system)
        H: Homography matrix
    
    Returns:
        (robot_x, robot_y): Robot coordinates (mm for robot commands)
    """
    if H is None:
        print("[WARNING] No homography! Using vision coords directly (WILL BE WRONG!)")
        return x, y
    
    # Transform using homography
    vision_pt = np.array([[[x, y]]], dtype=np.float32)
    robot_pt = cv2.perspectiveTransform(vision_pt, H).reshape(-1, 2)[0]
    return float(robot_pt[0]), float(robot_pt[1])

# Load homography on startup
HOMOGRAPHY = load_homography()

# ===========================
# SHARED MEMORY
# ===========================

# Shared Memory Names (must match vision-system-final.py)
MODULE_MEMORY_NAME = "ModuleData"
MODULE_MEMORY_SIZE = 4096
TRAY_MEMORY_NAME = "TrayData"
TRAY_MEMORY_SIZE = 4096

# ===========================
# SHARED MEMORY READERS
# ===========================

class ModuleDataReader:
    """Reads pickup module data from shared memory."""
    
    def __init__(self, name=MODULE_MEMORY_NAME, size=MODULE_MEMORY_SIZE):
        self.name = name
        self.size = size
        self.shm = None
        self._attach()
    
    def _attach(self):
        try:
            self.shm = shared_memory.SharedMemory(name=self.name, create=False)
            print(f"[SHM] ✅ Attached to module data: {self.name}")
        except FileNotFoundError:
            print(f"[SHM] ❌ Module memory not found. Start vision-system-final.py first!")
            self.shm = None
    
    def read(self):
        """Read pickup module data."""
        if self.shm is None:
            return {"modules": [], "timestamp": 0}
        
        try:
            length = struct.unpack('I', bytes(self.shm.buf[:4]))[0]
            if length == 0 or length > self.size - 4:
                return {"modules": [], "timestamp": 0}
            
            json_bytes = bytes(self.shm.buf[4:4+length])
            json_str = json_bytes.decode('utf-8')
            return json.loads(json_str)
        except Exception as e:
            print(f"[ERROR] Read module data failed: {e}")
            return {"modules": [], "timestamp": 0}
    
    def cleanup(self):
        if self.shm:
            self.shm.close()


class TrayDataReader:
    """Reads tray grid data from shared memory."""
    
    def __init__(self, name=TRAY_MEMORY_NAME, size=TRAY_MEMORY_SIZE):
        self.name = name
        self.size = size
        self.shm = None
        self._attach()
    
    def _attach(self):
        try:
            self.shm = shared_memory.SharedMemory(name=self.name, create=False)
            print(f"[SHM] ✅ Attached to tray data: {self.name}")
        except FileNotFoundError:
            print(f"[SHM] ❌ Tray memory not found. Start vision-system-final.py first!")
            self.shm = None
    
    def read(self):
        """Read tray grid data."""
        if self.shm is None:
            return {"grid": [], "timestamp": 0}
        
        try:
            length = struct.unpack('I', bytes(self.shm.buf[:4]))[0]
            if length == 0 or length > self.size - 4:
                return {"grid": [], "timestamp": 0}
            
            json_bytes = bytes(self.shm.buf[4:4+length])
            json_str = json_bytes.decode('utf-8')
            return json.loads(json_str)
        except Exception as e:
            print(f"[ERROR] Read tray data failed: {e}")
            return {"grid": [], "timestamp": 0}
    
    def cleanup(self):
        if self.shm:
            self.shm.close()


# ===========================
# ROBOT CONTROLLER
# ===========================

class XArmController:
    """xArm Lite 6 controller for pick-and-place operations."""
    
    def __init__(self):
        # Robot connection
        self.robot_ip = CONFIG["robot_ip"]
        self.arm = XArmAPI(self.robot_ip)
        
        # Motion parameters
        self.tcp_speed = CONFIG["tcp_speed"]
        self.tcp_acc = CONFIG["tcp_acc"]
        
        # Pick/place heights
        self.safe_height = CONFIG["pick_place"]["safe_height"]
        self.pick_height = CONFIG["pick_place"]["pick_height"]
        self.place_height = CONFIG["pick_place"]["place_height"]
        
        # Initialize
        self._initialize_robot()
    
    def _initialize_robot(self):
        """Initialize robot connection and settings."""
        print(f"\n[Robot] Connecting to {self.robot_ip}...")
        
        self.arm.motion_enable(enable=True)
        self.arm.set_mode(0)
        self.arm.set_state(state=0)
        time.sleep(0.5)
        
        # Initialize Lite6 Gripper
        print("[Robot] Initializing Lite6 gripper...")
        code = self.arm.open_lite6_gripper()
        if code != 0:
            print(f"[Robot] ⚠️ Gripper open returned code: {code}")
        time.sleep(1)
        
        # Set TCP payload for Lite6 Gripper (empty)
        self.arm.set_tcp_load(0.277, [0, 0, 30])
        
        print("[Robot] Gripper ready")
        
        print(f"[Robot] ✅ Connected")
        print(f"  Speed: {self.tcp_speed} mm/s")
        print(f"  Acceleration: {self.tcp_acc} mm/s²")
    
    def check_and_recover(self):
        """Check robot state and recover from errors."""
        code, state = self.arm.get_state()
        if state > 2:
            print(f"[Robot] State {state} - Recovering...")
            self.arm.clean_error()
            self.arm.clean_warn()
            self.arm.motion_enable(enable=True)
            self.arm.set_mode(0)
            self.arm.set_state(0)
            time.sleep(1)
            
            # Verify recovery
            code, state = self.arm.get_state()
            if state <= 2:
                print(f"[Robot] ✅ Recovered, state: {state}")
            else:
                print(f"[Robot] ⚠️ Still in error, state: {state}")
    
    def calculate_gripper_yaw(self, object_angle_deg):
        """
        Calculate gripper yaw angle to align with object.
        Simply uses the module angle directly (no offset).
        
        Args:
            object_angle_deg: Object orientation from YOLO detection (0-180°)
            
        Returns:
            yaw: Gripper yaw angle in degrees (same as module angle)
        """
        # Use module angle directly - no calculation needed!
        yaw = object_angle_deg
        
        # Normalize to [-180, 180]
        while yaw > 180:
            yaw -= 360
        while yaw < -180:
            yaw += 360
            
        return yaw
    
    def pick_module(self, x, y, angle):
        """
        Pick module from pickup area at detected center position.
        
        Args:
            x, y: Module center in VISION coordinates (from vision system)
            angle: Module orientation in degrees (0-180° from YOLO)
        """
        # Transform vision coordinates → robot coordinates (REQUIRED!)
        robot_x, robot_y = transform_vision_to_robot(x, y, HOMOGRAPHY)
        
        # Calculate gripper yaw to align with module
        gripper_yaw = self.calculate_gripper_yaw(angle)
        
        print(f"\n[Pick] Module detected at vision ({x:.1f}, {y:.1f}) mm")
        print(f"[Pick] Transformed to robot ({robot_x:.1f}, {robot_y:.1f}) mm")
        print(f"[Pick] Object angle: {angle:.1f}° → Gripper yaw: {gripper_yaw:.1f}° (matched)")
        
        # Move to safe height above target with correct angle
        code = self.arm.set_position(
            x=robot_x, y=robot_y, z=self.safe_height,
            roll=180, pitch=0, yaw=gripper_yaw,
            speed=self.tcp_speed, mvacc=self.tcp_acc, wait=True
        )
        if code != 0:
            print(f"[ERROR] Failed to move to safe position: {code}")
            return False
        
        # Lower to pick height
        code, current_pos = self.arm.get_position()
        current_pos[2] = self.pick_height
        code = self.arm.set_position(*current_pos, speed=100, mvacc=500, wait=True)
        if code != 0:
            print(f"[ERROR] Failed to lower: {code}")
            return False
        
        # Close gripper
        print("[Pick] Closing gripper...")
        code = self.arm.close_lite6_gripper()
        if code != 0:
            print(f"[Pick] ⚠️ Gripper close returned code: {code}")
        time.sleep(0.5)
        
        # Set TCP payload with object (gripper + object)
        self.arm.set_tcp_load(0.35, [0, 0, 40])
        
        # Lift to safe height
        current_pos[2] = self.safe_height
        code = self.arm.set_position(*current_pos, speed=self.tcp_speed, 
                                     mvacc=self.tcp_acc, wait=True)
        if code != 0:
            print(f"[ERROR] Failed to lift: {code}")
            return False
        
        print("[Pick] ✅ Success")
        return True
    
    def place_module(self, x, y):
        """
        Place module in tray slot.
        Always places at 0° orientation (pulltab at bottom).
        Uses placement coordinates (with offset to avoid obstacles).
        
        Args:
            x, y: Placement position in mm (real-world coordinates)
        """
        print(f"\n[Place] Slot at ({x:.1f}, {y:.1f}) mm")
        print(f"[Place] Placing at 0° (pulltab at bottom)")
        
        # Place at 0° (module vertical, pulltab at bottom)
        placement_yaw = 0
        
        # Move to safe height above target
        code = self.arm.set_position(
            x=x, y=y, z=self.safe_height,
            roll=180, pitch=0, yaw=placement_yaw,  # ← Always 0° for consistent orientation
            speed=self.tcp_speed, mvacc=self.tcp_acc, wait=True
        )
        if code != 0:
            print(f"[ERROR] Failed to move to safe position: {code}")
            return False
        
        # Lower to place height
        code, current_pos = self.arm.get_position()
        current_pos[2] = self.place_height
        code = self.arm.set_position(*current_pos, speed=100, mvacc=500, wait=True)
        if code != 0:
            print(f"[ERROR] Failed to lower: {code}")
            return False
        
        # Open gripper
        print("[Place] Opening gripper...")
        code = self.arm.open_lite6_gripper()
        if code != 0:
            print(f"[Place] ⚠️ Gripper open returned code: {code}")
        time.sleep(0.5)
        
        # Reset TCP payload (gripper only, no object)
        self.arm.set_tcp_load(0.277, [0, 0, 30])
        
        # Lift to safe height
        current_pos[2] = self.safe_height
        code = self.arm.set_position(*current_pos, speed=self.tcp_speed, 
                                     mvacc=self.tcp_acc, wait=True)
        if code != 0:
            print(f"[ERROR] Failed to lift: {code}")
            return False
        
        print("[Place] ✅ Success")
        return True
    
    def go_home(self):
        """Return to home position and stop gripper."""
        print("\n[Home] Returning...")
        
        # Stop gripper first
        code = self.arm.stop_lite6_gripper()
        if code == 0:
            print("[Home] Gripper stopped")
        
        # Go to home position
        code = self.arm.move_gohome(wait=True)
        if code == 0:
            print("[Home] ✅ Home position reached")
            return True
        else:
            print(f"[ERROR] Failed to go home: {code}")
            return False
    
    def shutdown(self):
        """Shutdown robot safely."""
        print("\n[Robot] Shutting down...")
        try:
            # Stop gripper
            self.arm.stop_lite6_gripper()
            print("[Robot] Gripper stopped")
            
            # Open gripper
            self.arm.open_lite6_gripper()
            time.sleep(0.5)
            
            # Go home
            self.go_home()
            
            # Set to stopped state
            self.arm.set_state(4)
            self.arm.disconnect()
            print("[Robot] ✅ Shutdown complete")
        except Exception as e:
            print(f"[ERROR] Shutdown error: {e}")


# ===========================
# PICK-AND-PLACE LOGIC
# ===========================

class PickPlaceController:
    """Main controller for automated pick-and-place."""
    
    def __init__(self):
        self.robot = XArmController()
        self.module_reader = ModuleDataReader()
        self.tray_reader = TrayDataReader()
        self.running = False
    
    def get_next_empty_slot(self, grid):
        """Find next empty slot in tray grid."""
        for row_data in grid:
            for slot in row_data:
                if not slot.get("occupied", False):
                    return slot
        return None
    
    def get_placement_coords(self, slot):
        """
        Get placement coordinates with offset.
        Uses placement_x/placement_y (with offset) from calibration.json
        Falls back to center (x_mm/y_mm) if placement coords not available.
        """
        # Check if placement coordinates exist (with offset)
        if 'placement_x' in slot and 'placement_y' in slot:
            x = slot['placement_x']
            y = slot['placement_y']
            # Calculate offset for display
            offset_x = x - slot['x_mm']
            offset_y = y - slot['y_mm']
            return x, y, offset_x, offset_y
        else:
            # Fallback to center (no offset)
            return slot['x_mm'], slot['y_mm'], 0.0, 0.0
    
    def run_interactive(self):
        """Run pick-and-place with user confirmation."""
        print("\n" + "="*60)
        print("PICK-AND-PLACE CONTROLLER - INTERACTIVE MODE")
        print("="*60)
        print("Commands:")
        print("  ENTER = Execute next operation")
        print("  'h' = Go home")
        print("  'q' = Quit")
        print("="*60 + "\n")
        
        self.running = True
        
        try:
            while self.running:
                # Read data from vision system
                module_data = self.module_reader.read()
                tray_data = self.tray_reader.read()
                
                pickup_modules = module_data.get("modules", [])
                grid = tray_data.get("grid", [])
                
                # Status
                if len(grid) > 0:
                    occupied = sum(1 for row in grid for slot in row if slot.get("occupied", False))
                    total = sum(len(row) for row in grid)
                    print(f"\n[Status] Pickup: {len(pickup_modules)} | Tray: {occupied}/{total}")
                else:
                    print(f"\n[Status] Pickup: {len(pickup_modules)} | Tray: No data")
                
                # Check if modules available
                if len(pickup_modules) == 0:
                    print("[Waiting] No modules in pickup area...")
                    time.sleep(1)
                    continue
                
                # Check if tray slots available
                if len(grid) == 0:
                    print("[Waiting] No tray data available...")
                    time.sleep(1)
                    continue
                
                # Find next empty slot
                slot = self.get_next_empty_slot(grid)
                if slot is None:
                    print("[Complete] ✅ All tray slots filled!")
                    print("Press ENTER to continue or 'q' to quit...")
                    user_input = input().strip().lower()
                    if user_input == 'q':
                        break
                    continue
                
                # Get first module from pickup area
                module = pickup_modules[0]
                
                # Get placement coordinates (with offset)
                place_x, place_y, offset_x, offset_y = self.get_placement_coords(slot)
                
                # Display operation
                print("\n" + "-"*60)
                print("[Next Operation]")
                print(f"  Pickup: Module M{module['id']}")
                print(f"    Position: ({module['x']:.1f}, {module['y']:.1f}) mm")
                print(f"    Angle: {module['angle']:.1f}°")
                print(f"  Place: Slot [{slot['row']},{slot['col']}]")
                print(f"    Center: ({slot['x_mm']:.1f}, {slot['y_mm']:.1f}) mm")
                if offset_x != 0.0 or offset_y != 0.0:
                    print(f"    Placement: ({place_x:.1f}, {place_y:.1f}) mm")
                    print(f"    Offset: ({offset_x:+.1f}, {offset_y:+.1f}) mm from center")
                else:
                    print(f"    Placement: ({place_x:.1f}, {place_y:.1f}) mm (center)")
                print("-"*60)
                print("\nPress ENTER to execute | 'h' for home | 'q' to quit")
                
                # User confirmation
                user_input = input().strip().lower()
                
                if user_input == 'q':
                    break
                elif user_input == 'h':
                    self.robot.check_and_recover()
                    self.robot.go_home()
                    continue
                elif user_input == '':  # ENTER
                    # Execute operation
                    self.robot.check_and_recover()
                    
                    # Pick
                    success_pick = self.robot.pick_module(
                        module['x'],
                        module['y'],
                        module['angle']
                    )
                    
                    if not success_pick:
                        print("[ERROR] ❌ Pick failed!")
                        input("Press ENTER to continue...")
                        continue
                    
                    # Place (using placement coordinates with offset)
                    success_place = self.robot.place_module(place_x, place_y)
                    
                    if success_place:
                        print("\n✅ Operation completed successfully!")
                    else:
                        print("\n❌ Place failed!")
                    
                    time.sleep(0.5)
        
        except KeyboardInterrupt:
            print("\n\n[Info] Ctrl+C detected")
        
        finally:
            self.stop()
    
    def stop(self):
        """Stop controller and cleanup."""
        self.running = False
        print("\n[Shutdown] Stopping...")
        self.robot.shutdown()
        self.module_reader.cleanup()
        self.tray_reader.cleanup()
        print("[Shutdown] ✅ Complete\n")


# ===========================
# MAIN
# ===========================

def main():
    """Main entry point."""
    print("\n" + "="*60)
    print("xArm Robot Controller")
    print("="*60)
    print("Make sure vision-system-final.py is running first!")
    print("="*60 + "\n")
    
    try:
        controller = PickPlaceController()
        controller.run_interactive()
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()