import cv2
import pyautogui
import time
import math
import numpy as np

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Webcam not detected!")
    exit()

print("Webcam initialized successfully!")
print("Loading hand detection...")

# Try to use MediaPipe's Tasks API
try:
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    
    # Create hand landmarker
    base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.5
    )
    detector = vision.HandLandmarker.create_from_options(options)
    HAND_DETECTION_READY = True
    print("Hand detection loaded successfully!")
    
except Exception as e:
    print(f"Warning: {e}")
    print("Hand detection will be unavailable")
    HAND_DETECTION_READY = False

prev_x = None
gesture_time = 0

print("Starting gesture control...")
print("Press ESC to exit")
print()

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Error reading from webcam")
        break
    
    # Mirror the frame
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    
    if HAND_DETECTION_READY:
        try:
            # Prepare image for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect hands using the new API
            detection_result = detector.detect_for_video(rgb_frame, int(time.time() * 1000))
            
            if detection_result.hand_landmarks:
                for hand_landmarks in detection_result.hand_landmarks:
                    # Draw landmarks manually
                    for i, landmark in enumerate(hand_landmarks):
                        x_pixel = min(int(landmark.x * w), w - 1)
                        y_pixel = min(int(landmark.y * h), h - 1)
                        cv2.circle(frame, (x_pixel, y_pixel), 4, (0, 255, 0), -1)
                    
                    # Draw connections
                    connections = [
                        (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
                        (0, 5), (5, 6), (6, 7), (7, 8),  # Index
                        (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
                        (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
                        (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
                    ]
                    
                    for start, end in connections:
                        start_pos = (min(int(hand_landmarks[start].x * w), w - 1),
                                   min(int(hand_landmarks[start].y * h), h - 1))
                        end_pos = (min(int(hand_landmarks[end].x * w), w - 1),
                                 min(int(hand_landmarks[end].y * h), h - 1))
                        cv2.line(frame, start_pos, end_pos, (0, 255, 0), 2)
                    
                    # Get index finger position
                    index_x = hand_landmarks[8].x
                    index_y = hand_landmarks[8].y
                    
                    # Get hand center for better gesture recognition
                    hand_center_x = hand_landmarks[9].x
                    hand_center_y = hand_landmarks[9].y
                    
                    # More reliable finger detection - check if tip is above PIP joint
                    thumb_extended = hand_landmarks[4].y < hand_landmarks[3].y - 0.02
                    index_extended = hand_landmarks[8].y < hand_landmarks[6].y - 0.02
                    middle_extended = hand_landmarks[12].y < hand_landmarks[10].y - 0.02
                    ring_extended = hand_landmarks[16].y < hand_landmarks[14].y - 0.02
                    pinky_extended = hand_landmarks[20].y < hand_landmarks[18].y - 0.02
                    
                    # Count extended fingers
                    fingers_extended = sum([thumb_extended, index_extended, middle_extended, ring_extended, pinky_extended])
                    
                    # Display finger count on screen for debugging
                    cv2.putText(frame, f"Fingers Extended: {fingers_extended}/5", (10, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                    
                    # Show individual finger states
                    finger_text = f"T:{int(thumb_extended)} I:{int(index_extended)} M:{int(middle_extended)} R:{int(ring_extended)} P:{int(pinky_extended)}"
                    cv2.putText(frame, finger_text, (10, 230),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
                    
                    current_time = time.time()
                    
                    # Open palm detection - all or most fingers extended
                    if fingers_extended >= 4 and current_time - gesture_time > 0.8:
                        print(f">>> PLAY/PAUSE GESTURE! Fingers extended: {fingers_extended}")
                        cv2.putText(frame, "PLAY/PAUSE!", (w//2 - 120, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                        pyautogui.press('space')
                        gesture_time = current_time
                        prev_x = None
                    
                    # Swipe right detection (hand moving right)
                    elif prev_x is not None and index_x - prev_x > 0.08 and current_time - gesture_time > 0.8 and fingers_extended <= 2:
                        print(f">>> NEXT VIDEO! Swipe distance: {index_x - prev_x:.3f}")
                        cv2.putText(frame, "NEXT VIDEO!", (w//2 - 120, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
                        pyautogui.hotkey('shift', 'n')
                        gesture_time = current_time
                        prev_x = None
                    
                    # Swipe left detection (hand moving left)
                    elif prev_x is not None and prev_x - index_x > 0.08 and current_time - gesture_time > 0.8 and fingers_extended <= 2:
                        print(f">>> PREVIOUS VIDEO! Swipe distance: {prev_x - index_x:.3f}")
                        cv2.putText(frame, "PREVIOUS VIDEO!", (w//2 - 120, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
                        pyautogui.hotkey('shift', 'p')
                        gesture_time = current_time
                        prev_x = None
                    else:
                        prev_x = index_x
        
        except Exception as e:
            pass
    
    # Display UI text
    cv2.putText(frame, "Gesture YouTube Control", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, "Palm=Play/Pause | Right Swipe=Next | Left Swipe=Previous", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    cv2.putText(frame, "Press ESC to exit", (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    
    if HAND_DETECTION_READY:
        cv2.putText(frame, "Status: HAND DETECTION ACTIVE", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    else:
        cv2.putText(frame, "Status: Webcam Only", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)
    
    # Show the frame
    cv2.imshow("Gesture YouTube Control", frame)
    
    # Exit on ESC key
    if cv2.waitKey(1) & 0xFF == 27:
        print("\nExiting...")
        break

cap.release()
cv2.destroyAllWindows()
print("Done!")
