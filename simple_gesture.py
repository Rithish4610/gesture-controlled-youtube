import cv2
import pyautogui
import time

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Webcam not detected!")
    exit()

print("Webcam initialized!")
print("Loading MediaPipe...")

try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    
    base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
    detector = vision.HandLandmarker.create_from_options(options)
    
    print("MediaPipe loaded successfully!")
    DETECTION_READY = True
except:
    print("MediaPipe initialization failed!")
    DETECTION_READY = False
    cap.release()
    exit()

prev_hand_x = None
gesture_cooldown = time.time()
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    try:
        # Detect hands
        results = detector.detect_for_video(rgb_frame, frame_count)
        
        if results and results.hand_landmarks and len(results.hand_landmarks) > 0:
            hand = results.hand_landmarks[0]
            
            # Draw hand
            for i, lm in enumerate(hand):
                x = min(int(lm.x * w), w-1)
                y = min(int(lm.y * h), h-1)
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
            
            # Check fingers - compare tip with PIP joint
            index_y = hand[8].y
            index_x = hand[8].x
            middle_y = hand[12].y
            ring_y = hand[16].y
            pinky_y = hand[20].y
            thumb_y = hand[4].y
            
            # Count extended fingers (tip lower than PIP = extended)
            index_ext = (index_y < hand[6].y)
            middle_ext = (middle_y < hand[10].y)
            ring_ext = (ring_y < hand[14].y)
            pinky_ext = (pinky_y < hand[18].y)
            thumb_ext = (thumb_y < hand[2].y)
            
            extended = sum([index_ext, middle_ext, ring_ext, pinky_ext, thumb_ext])
            
            current_time = time.time()
            
            # Debug output every frame
            print(f"Hand detected | Fingers: {extended} | Index X: {index_x:.2f} | Prev: {prev_hand_x}")
            
            # PLAY/PAUSE - Open palm (4+ fingers)
            if extended >= 4 and current_time - gesture_cooldown > 0.8:
                print(f">>> GESTURE DETECTED: PLAY/PAUSE (Fingers: {extended}) <<<")
                pyautogui.press('space')
                gesture_cooldown = current_time
                prev_hand_x = None
            
            # SWIPE RIGHT - Next (index finger moved right significantly)
            elif prev_hand_x and index_x - prev_hand_x > 0.15 and current_time - gesture_cooldown > 0.8 and extended <= 2:
                print(f">>> GESTURE DETECTED: SWIPE RIGHT (Distance: {index_x - prev_hand_x:.3f}) <<<")
                pyautogui.hotkey('shift', 'n')
                gesture_cooldown = current_time
                prev_hand_x = None
            
            # SWIPE LEFT - Previous (index finger moved left significantly)
            elif prev_hand_x and prev_hand_x - index_x > 0.15 and current_time - gesture_cooldown > 0.8 and extended <= 2:
                print(f">>> GESTURE DETECTED: SWIPE LEFT (Distance: {prev_hand_x - index_x:.3f}) <<<")
                pyautogui.hotkey('shift', 'p')
                gesture_cooldown = current_time
                prev_hand_x = None
            else:
                prev_hand_x = index_x
            
            # Display info
            cv2.putText(frame, f"Fingers: {extended}/5", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
            finger_str = f"I:{int(index_ext)} M:{int(middle_ext)} R:{int(ring_ext)} P:{int(pinky_ext)} T:{int(thumb_ext)}"
            cv2.putText(frame, finger_str, (10, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 1)
    
    except Exception as e:
        print(f"Error: {e}")
        pass
    
    # UI
    cv2.putText(frame, "Gesture Control", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, "Palm=Play/Pause | Swipe=Next/Prev | ESC=Exit", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    
    cv2.imshow("Gesture YouTube Control", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
