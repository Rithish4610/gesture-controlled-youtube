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
gesture_cooldown = 0.5

print("Gesture Control Started!")
print("Gestures:")
print("- Raise hand (open palm): Play/Pause")
print("- Move right: Next Video")
print("- Move left: Previous Video")
print("- Close window to stop")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)  # Mirror the frame
    h, w = frame.shape[:2]
    
    # Convert to HSV for better skin detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define skin color range in HSV (broader range)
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
                            print(f"✋ OPEN PALM detected - Play/Pause")
                            pyautogui.press('space')
                            last_gesture_time = current_time
                        
                        # Swipe right
                        elif distance > 25 and dx > 15:
                            print(f"→ SWIPE RIGHT detected - Next Video")
                            pyautogui.hotkey('shift', 'n')
                            last_gesture_time = current_time
                        
                        # Swipe left
                        elif distance > 25 and dx < -15:
                            print(f"← SWIPE LEFT detected - Previous Video")
                            pyautogui.hotkey('shift', 'p')
                            last_gesture_time = current_time
                
                prev_centroid = centroid
                
                # Display info
                cv2.putText(frame, f"Area: {area}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Height: {hand_height}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Pos: ({cx}, {cy})", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    else:
        prev_centroid = None
        motion_history = []
    
    # Display mask for debugging
    mask_display = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    combined = np.hstack([frame, mask_display])
    
    cv2.imshow('Gesture Control (L: Video, R: Mask)', combined)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Gesture Control Stopped!")
