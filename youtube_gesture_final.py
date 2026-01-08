import cv2
import numpy as np
import pyautogui
import time

# Setup webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Motion tracking variables
prev_centroid = None
motion_history = []
last_gesture_time = 0
gesture_cooldown = 0.3  # Reduced for faster response

print("=" * 60)
print("GESTURE CONTROLLED YOUTUBE v2.0 - MOTION TRACKING")
print("=" * 60)
print("\nGestures Detected:")
print("  ✋ Open Palm (raise hand): SPACE = Play/Pause")
print("  → Move Right: SHIFT+N = Next Video")
print("  ← Move Left: SHIFT+P = Previous Video")
print("\nInstructions:")
print("  1. Open YouTube in a browser")
print("  2. Start playing a video")
print("  3. Use hand gestures in front of webcam")
print("  4. Press 'Q' in the video window to quit")
print("\n" + "=" * 60 + "\n")

gesture_log = []

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)  # Mirror the frame
    h, w = frame.shape[:2]
    
    # Convert to HSV for better skin detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define skin color range in HSV (broader range for different skin tones)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    
    # Also include reddish tones
    lower_skin2 = np.array([170, 20, 70], dtype=np.uint8)
    upper_skin2 = np.array([180, 255, 255], dtype=np.uint8)
    
    mask1 = cv2.inRange(hsv, lower_skin, upper_skin)
    mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
    mask = cv2.bitwise_or(mask1, mask2)
    
    # Morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    gesture_detected = "None"
    
    if contours:
        # Get largest contour (hand)
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        if area > 500:  # Minimum hand size
            # Draw contour
            cv2.drawContours(frame, [largest_contour], 0, (0, 255, 0), 2)
            
            # Get centroid
            M = cv2.moments(largest_contour)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                centroid = (cx, cy)
                
                # Draw centroid
                cv2.circle(frame, centroid, 8, (0, 0, 255), -1)
                
                # Calculate bounding rect height (rough hand opening indicator)
                x, y, w_rect, h_rect = cv2.boundingRect(largest_contour)
                hand_height = h_rect
                
                dx, dy = 0, 0  # Initialize motion variables
                
                # Track motion
                if prev_centroid:
                    dx = centroid[0] - prev_centroid[0]
                    dy = centroid[1] - prev_centroid[1]
                    distance = np.sqrt(dx**2 + dy**2)
                    
                    motion_history.append((dx, dy, distance, hand_height))
                    if len(motion_history) > 10:
                        motion_history.pop(0)
                    
                    # Gesture recognition
                    current_time = time.time()
                    if current_time - last_gesture_time > gesture_cooldown:
                        
                        # Open palm gesture - high hand position + large hand height
                        if cy < h * 0.4 and hand_height > 80:
                            gesture_detected = "OPEN PALM"
                            print(f"✋ OPEN PALM detected → Sending SPACE (Play/Pause)")
                            pyautogui.press('space')
                            last_gesture_time = current_time
                            gesture_log.append((time.strftime("%H:%M:%S"), "OPEN PALM"))
                        
                        # Swipe right
                        elif distance > 25 and dx > 15:
                            gesture_detected = "SWIPE RIGHT"
                            print(f"→ SWIPE RIGHT detected → Sending SHIFT+N (Next Video)")
                            pyautogui.hotkey('shift', 'n')
                            last_gesture_time = current_time
                            gesture_log.append((time.strftime("%H:%M:%S"), "SWIPE RIGHT"))
                        
                        # Swipe left
                        elif distance > 25 and dx < -15:
                            gesture_detected = "SWIPE LEFT"
                            print(f"← SWIPE LEFT detected → Sending SHIFT+P (Previous Video)")
                            pyautogui.hotkey('shift', 'p')
                            last_gesture_time = current_time
                            gesture_log.append((time.strftime("%H:%M:%S"), "SWIPE LEFT"))
                
                prev_centroid = centroid
                
                # Display info
                info_y = 30
                cv2.putText(frame, f"Hand Area: {area}", (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                info_y += 35
                cv2.putText(frame, f"Height: {hand_height}", (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                info_y += 35
                cv2.putText(frame, f"Motion: ({dx:+.0f}, {dy:+.0f})", (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                info_y += 35
                if gesture_detected != "None":
                    cv2.putText(frame, f"GESTURE: {gesture_detected}", (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 3)
    else:
        prev_centroid = None
        motion_history = []
    
    # Display mask for debugging
    mask_display = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    combined = np.hstack([frame, mask_display])
    
    # Add text to combined image
    cv2.putText(combined, "Press Q to quit", (w//2 - 60, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.imshow('Gesture Control (Left: Video Feed, Right: Skin Detection)', combined)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 60)
print("GESTURE CONTROL STOPPED")
print("=" * 60)
if gesture_log:
    print(f"\nTotal Gestures Detected: {len(gesture_log)}")
    print("\nGesture History:")
    for timestamp, gesture in gesture_log[-10:]:  # Show last 10
        print(f"  {timestamp}: {gesture}")
else:
    print("No gestures detected during this session")
print()
