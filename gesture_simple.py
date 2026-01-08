import cv2
import pyautogui
import time
import numpy as np

print("Starting Gesture Control YouTube...")
print("This version uses simple motion and hand detection")
print()

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Webcam not available")
    exit()

cap.set(3, 640)
cap.set(4, 480)

gesture_cooldown = 0
last_gesture = ""
hand_history = []
fist_count = 0

print("Initializing...")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    
    # Convert to HSK for skin detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define skin color range in HSV
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    
    # Create mask for skin
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # Apply morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    current_time = time.time()
    
    if contours:
        # Get the largest contour (likely the hand)
        hand_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(hand_contour)
        
        if area > 1000:  # Only process if hand is large enough
            # Draw contour
            cv2.drawContours(frame, [hand_contour], 0, (0, 255, 0), 2)
            
            # Get bounding rectangle
            x, y, w_hand, h_hand = cv2.boundingRect(hand_contour)
            cv2.rectangle(frame, (x, y), (x + w_hand, y + h_hand), (0, 255, 0), 2)
            
            # Get hand center
            M = cv2.moments(hand_contour)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                
                # Store hand history for motion detection
                hand_history.append((cx, cy))
                if len(hand_history) > 15:
                    hand_history.pop(0)
                
                # Count defects (fingers)
                hull = cv2.convexHull(hand_contour)
                defects = cv2.convexityDefects(hand_contour, hull)
                
                finger_count = 0
                if defects is not None:
                    for i in range(defects.shape[0]):
                        s, e, f, d = defects[i, 0]
                        start = tuple(hand_contour[s][0])
                        end = tuple(hand_contour[e][0])
                        far = tuple(hand_contour[f][0])
                        
                        # Draw points
                        cv2.circle(frame, start, 5, (255, 0, 0), -1)
                        cv2.circle(frame, end, 5, (255, 0, 0), -1)
                        cv2.circle(frame, far, 5, (0, 255, 255), -1)
                        
                        # Count fingers based on defect depth
                        if d > 30:
                            finger_count += 1
                
                # Gesture detection based on finger count and motion
                if finger_count >= 4 and current_time - gesture_cooldown > 1.0:
                    print("[PLAY/PAUSE] Hand open detected!")
                    pyautogui.press('space')
                    gesture_cooldown = current_time
                    last_gesture = "PLAY/PAUSE"
                
                # Motion detection
                elif len(hand_history) >= 10 and current_time - gesture_cooldown > 1.0:
                    # Check if hand moved right
                    dx = hand_history[-1][0] - hand_history[0][0]
                    dy = hand_history[-1][1] - hand_history[0][1]
                    
                    if dx > 50 and abs(dy) < 30:  # Moving right
                        print("[NEXT] Swipe right detected!")
                        pyautogui.hotkey('shift', 'n')
                        gesture_cooldown = current_time
                        last_gesture = "NEXT"
                        hand_history.clear()
                    
                    elif dx < -50 and abs(dy) < 30:  # Moving left
                        print("[PREVIOUS] Swipe left detected!")
                        pyautogui.hotkey('shift', 'p')
                        gesture_cooldown = current_time
                        last_gesture = "PREVIOUS"
                        hand_history.clear()
                
                # Display info
                cv2.putText(frame, f"Fingers: {finger_count}", (10, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f"Hand Area: {area}", (10, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
    
    # Display UI
    cv2.putText(frame, "Gesture YouTube Control", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, "Palm=Play/Pause | Swipe=Next/Prev", (10, 120),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
    cv2.putText(frame, f"Last Gesture: {last_gesture}", (10, 150),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 1)
    cv2.putText(frame, "ESC=Exit", (10, 450),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
    
    # Show frame
    cv2.imshow("Gesture YouTube Control", frame)
    cv2.imshow("Skin Mask", mask)
    
    # Exit on ESC
    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        print("\nExiting...")
        break

cap.release()
cv2.destroyAllWindows()
print("Done!")
