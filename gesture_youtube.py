import cv2
import pyautogui
import time
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Webcam not detected!")
    exit()

print("Webcam initialized")
print("Initializing hand detection...")

# Try to create hand landmarker
hand_landmarker = None
HAND_DETECTION_READY = False

try:
    # Download model from: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
    # For now, try creating with default settings
    base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
    hand_landmarker = vision.HandLandmarker.create_from_options(options)
    print("Hand Landmarker loaded!")
    HAND_DETECTION_READY = True
except Exception as e:
    print(f"Hand Landmarker not available: {e}")
    print("Please download the model from:")
    print("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
    print("And place it in the same directory as this script")

prev_x = None
gesture_time = 0

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Error reading frame")
        break
    
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    
    if HAND_DETECTION_READY and hand_landmarker:
        try:
            # Convert frame to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect hands - use numpy array directly
            detection_result = hand_landmarker.detect_for_video(rgb_frame, int(time.time() * 1000))
            
            if detection_result.hand_landmarks:
                for hand_landmarks in detection_result.hand_landmarks:
                    # Draw landmarks
                    for i, landmark in enumerate(hand_landmarks):
                        x_pixel = int(landmark.x * w)
                        y_pixel = int(landmark.y * h)
                        cv2.circle(frame, (x_pixel, y_pixel), 4, (0, 255, 0), -1)
                    
                    # Draw connections
                    connections = [
                        (0, 1), (1, 2), (2, 3), (3, 4),
                        (0, 5), (5, 6), (6, 7), (7, 8),
                        (0, 9), (9, 10), (10, 11), (11, 12),
                        (0, 13), (13, 14), (14, 15), (15, 16),
                        (0, 17), (17, 18), (18, 19), (19, 20),
                    ]
                    
                    for start, end in connections:
                        start_pos = (int(hand_landmarks[start].x * w), int(hand_landmarks[start].y * h))
                        end_pos = (int(hand_landmarks[end].x * w), int(hand_landmarks[end].y * h))
                        cv2.line(frame, start_pos, end_pos, (0, 255, 0), 2)
                    
                    # Get hand position
                    index_tip = hand_landmarks[8]
                    x = index_tip.x
                    
                    # Check finger states
                    fingers_extended = 0
                    if hand_landmarks[4].y < hand_landmarks[3].y:  # Thumb
                        fingers_extended += 1
                    if hand_landmarks[8].y < hand_landmarks[6].y:  # Index
                        fingers_extended += 1
                    if hand_landmarks[12].y < hand_landmarks[10].y:  # Middle
                        fingers_extended += 1
                    if hand_landmarks[16].y < hand_landmarks[14].y:  # Ring
                        fingers_extended += 1
                    if hand_landmarks[20].y < hand_landmarks[18].y:  # Pinky
                        fingers_extended += 1
                    
                    current_time = time.time()
                    
                    # Detect gestures
                    if fingers_extended >= 4 and current_time - gesture_time > 1.0:
                        print("👐 PLAY/PAUSE")
                        pyautogui.press('space')
                        gesture_time = current_time
                    elif prev_x is not None and x - prev_x > 0.08 and current_time - gesture_time > 1.0:
                        print("▶️  NEXT VIDEO")
                        pyautogui.hotkey('shift', 'n')
                        gesture_time = current_time
                    elif prev_x is not None and prev_x - x > 0.08 and current_time - gesture_time > 1.0:
                        print("◀️  PREVIOUS VIDEO")
                        pyautogui.hotkey('shift', 'p')
                        gesture_time = current_time
                    
                    prev_x = x
        
        except Exception as e:
            print(f"Detection error: {e}")
    
    # Display UI
    cv2.putText(frame, "Gesture Control - ESC to exit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, "Open Hand=Play/Pause | Swipe=Next/Prev", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    
    status = "ACTIVE" if HAND_DETECTION_READY else "Model missing"
    color = (0, 255, 0) if HAND_DETECTION_READY else (0, 0, 255)
    cv2.putText(frame, f"Status: {status}", (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
    
    cv2.imshow("Gesture YouTube Control", frame)
    
    if cv2.waitKey(1) & 0xFF == 27:
        print("Exiting...")
        break

cap.release()
cv2.destroyAllWindows()
print("Done!")
