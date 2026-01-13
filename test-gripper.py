"""
Interactive Gripper Angle Tester
Connects to robot and lets you test different angle methods manually
"""

from xarm.wrapper import XArmAPI
import time
import json

# Load config
try:
    with open("config.json", "r") as f:
        CONFIG = json.load(f)
except:
    CONFIG = {"robot_ip": "192.168.1.151"}

ROBOT_IP = CONFIG.get("robot_ip", "192.168.1.151")

# Test position (safe position in workspace)
TEST_X = 250.0
TEST_Y = 150.0
TEST_Z_SAFE = 100.0

def calculate_yaw(angle, method):
    """Calculate yaw based on method."""
    if method == 1:
        yaw = angle + 90
    elif method == 2:
        yaw = angle - 90
    elif method == 3:
        yaw = angle
    else:
        yaw = angle + 90
    
    # Normalize
    while yaw > 180:
        yaw -= 360
    while yaw < -180:
        yaw += 360
    
    return yaw

def main():
    print("\n" + "="*70)
    print("INTERACTIVE GRIPPER ANGLE TESTER")
    print("="*70)
    print(f"Connecting to robot at {ROBOT_IP}...")
    
    # Connect to robot
    arm = XArmAPI(ROBOT_IP)
    arm.motion_enable(enable=True)
    arm.set_mode(0)
    arm.set_state(0)
    time.sleep(1)
    
    print("✅ Connected!")
    print("="*70)
    print("\nThis tool will move the gripper to different angles so you can")
    print("visually see which method aligns correctly with your modules.")
    print("\nThe robot will move to a test position and rotate the gripper.")
    print("="*70 + "\n")
    
    try:
        while True:
            print("\n" + "-"*70)
            print("TEST OPTIONS:")
            print("-"*70)
            print("1. Test angle with Method 1 (angle + 90)")
            print("2. Test angle with Method 2 (angle - 90)")
            print("3. Test angle with Method 3 (angle)")
            print("4. Go to home position")
            print("5. Exit")
            print("-"*70)
            
            choice = input("\nSelect option (1-5): ").strip()
            
            if choice == '5':
                break
            elif choice == '4':
                print("\n[Home] Going home...")
                arm.move_gohome(wait=True)
                print("✅ Home position reached")
                continue
            elif choice not in ['1', '2', '3']:
                print("Invalid choice!")
                continue
            
            method = int(choice)
            
            # Get module angle
            print("\n" + "="*70)
            angle_input = input("Enter module angle (0-180°, or 'b' to go back): ").strip()
            
            if angle_input.lower() == 'b':
                continue
            
            try:
                module_angle = float(angle_input)
                if module_angle < 0 or module_angle > 180:
                    print("Angle must be between 0 and 180!")
                    continue
            except ValueError:
                print("Invalid angle!")
                continue
            
            # Calculate gripper yaw
            gripper_yaw = calculate_yaw(module_angle, method)
            
            print(f"\nModule angle: {module_angle:.1f}°")
            print(f"Method {method}: Gripper will rotate to {gripper_yaw:.1f}°")
            print("\n[Robot] Moving to test position...")
            
            # Move to test position with calculated yaw
            code = arm.set_position(
                x=TEST_X, y=TEST_Y, z=TEST_Z_SAFE,
                roll=180, pitch=0, yaw=gripper_yaw,
                speed=200, mvacc=500, wait=True
            )
            
            if code == 0:
                print("✅ Position reached!")
                print("\n" + "="*70)
                print("OBSERVE THE GRIPPER:")
                print("="*70)
                print("Place a module below the gripper at the angle you entered.")
                print("Does the gripper align PERPENDICULAR to the module's long side?")
                print("  • YES ✅ → This method works for this angle!")
                print("  • NO ❌  → Try a different method")
                print("="*70)
            else:
                print(f"❌ Movement failed with code: {code}")
            
            input("\nPress ENTER to continue...")
    
    except KeyboardInterrupt:
        print("\n\nExiting...")
    
    finally:
        print("\n[Shutdown] Cleaning up...")
        arm.move_gohome(wait=True)
        arm.set_state(4)
        arm.disconnect()
        print("✅ Disconnected\n")

if __name__ == "__main__":
    main()