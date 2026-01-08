import cv2
import pyautogui
import time
from cvzone.HandTrackingModule import HandDetector

# Initialize camera
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# Initialize hand detector with cvzone
detector = HandDetector(detectionCon=0.7, maxHands=1)

prev_hand_x = None
gesture_cooldown = time.time()
last_gesture = ""

print("Hand Gesture YouTube Control Starting...")
print("Gestures:")
print("  - Open Palm = Play/Pause")
print("  - Pinch (thumb + index) = Volume Control")
print("  - Two Fingers Up = Next Video")
print("  - Fist = Previous Video")
print("Press ESC to exit\n")

while True:
    success, img = cap.read()
    if not success:
        break
    
    # Detect hands
    hands, img = detector.findHands(img, draw=True, flipType=True)
    
    current_time = time.time()
    
    if hands:
        hand = hands[0]  # Get first hand
        lmList = hand["lmList"]  # List of 21 landmarks
        handType = hand["type"]  # Left or Right
        
        if len(lmList) > 0:
            # Get finger states
            fingers = detector.fingersUp(hand)
            # fingers is a list: [thumb, index, middle, ring, pinky]
            
            # Get hand position (middle of palm)
            hand_center = hand["center"]
            hand_x = hand_center[0] / 1280  # Normalize to 0-1
            
            # Count extended fingers
            fingers_count = sum(fingers)
            
            # Display finger count and gesture on frame
            cv2.putText(img, f"Fingers: {fingers_count}", (20, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
            cv2.putText(img, f"Gesture: {last_gesture}", (20, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            # ===== GESTURE DETECTION =====
            
            # OPEN PALM (all 5 fingers up) = Play/Pause
            if fingers_count >= 4 and current_time - gesture_cooldown > 1.0:
                print("[PLAY/PAUSE] Open palm detected!")
                pyautogui.press('space')
                gesture_cooldown = current_time
                last_gesture = "PLAY/PAUSE"
            
            # PINCH (thumb + index, others down) = Volume Control
            elif fingers[0] and fingers[1] and not fingers[2] and not fingers[3] and not fingers[4]:
                if current_time - gesture_cooldown > 1.0:
                    # Check distance between thumb and index
                    thumb_pos = lmList[4]
                    index_pos = lmList[8]
                    distance = ((thumb_pos[0] - index_pos[0])**2 + (thumb_pos[1] - index_pos[1])**2)**0.5
                    
                    if distance < 50:  # Pinch detected
                        print("[VOLUME MUTE] Pinch detected!")
                        pyautogui.press('m')  # Mute on YouTube
                        gesture_cooldown = current_time
                        last_gesture = "MUTE"
            
            # TWO FINGERS UP (index + middle only) = Next Video
            elif fingers[1] and fingers[2] and not fingers[0] and not fingers[3] and not fingers[4]:
                if current_time - gesture_cooldown > 1.0:
                    print("[NEXT VIDEO] Two fingers up detected!")
                    pyautogui.hotkey('shift', 'n')
                    gesture_cooldown = current_time
                    last_gesture = "NEXT"
            
            # FIST (all fingers down) = Previous Video
            elif fingers_count == 0 and current_time - gesture_cooldown > 1.0:
                print("[PREVIOUS VIDEO] Fist detected!")
                pyautogui.hotkey('shift', 'p')
                gesture_cooldown = current_time
                last_gesture = "PREVIOUS"
            
            # PEACE SIGN (index + middle + ring up) = Pause
            elif fingers[1] and fingers[2] and fingers[3] and not fingers[0] and not fingers[4]:
                if current_time - gesture_cooldown > 1.0:
                    print("[PAUSE] Peace sign detected!")
                    pyautogui.press('k')  # Pause on YouTube
                    gesture_cooldown = current_time
                    last_gesture = "PAUSE"
            
            # THUMB UP (only thumb) = Like Video
            elif fingers[0] and not fingers[1] and not fingers[2] and not fingers[3] and not fingers[4]:
                if current_time - gesture_cooldown > 1.0:
                    print("[LIKE] Thumbs up detected!")
                    last_gesture = "LIKE"
                    gesture_cooldown = current_time
            
            prev_hand_x = hand_x
    
    # Display instructions
    cv2.putText(img, "Gesture YouTube Control", (20, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 2)
    cv2.putText(img, "Palm=Play/Pause | Fist=Previous | 2Fingers=Next | Pinch=Mute", (20, 700),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
    cv2.putText(img, "ESC=Exit", (20, 680),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
    
    # Show frame
    cv2.imshow("Gesture YouTube Control", img)
    
    # Exit on ESC
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        print("\nExiting...")
        break

cap.release()
cv2.destroyAllWindows()
print("Done!")
