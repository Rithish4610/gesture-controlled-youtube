import cv2
import pyautogui
import time
import numpy as np
from collections import deque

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
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    detector = vision.HandLandmarker.create_from_options(options)
    HAND_DETECTION_READY = True
    print("Hand detection loaded successfully!")
    
except Exception as e:
    print(f"Error: {e}")
    print("Hand detection failed!")
    HAND_DETECTION_READY = False
    exit()

# Store previous hand positions for swipe detection
prev_positions = deque(maxlen=10)
gesture_time = 0
last_gesture = ""

print("Starting gesture control...")
print("Show your hand to the camera!")
print("Press ESC to exit")
print()

frame_count = 0

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Error reading from webcam")
        break
    
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    
    frame_count += 1
    
    if HAND_DETECTION_READY:
        try:
            # Prepare image
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect hands
            detection_result = detector.detect_for_video(rgb_frame, frame_count)
            
            if detection_result.hand_landmarks:
                hand_landmarks = detection_result.hand_landmarks[0]
                
                # Draw all landmarks
                for i, landmark in enumerate(hand_landmarks):
                    x_pixel = min(int(landmark.x * w), w - 1)
                    y_pixel = min(int(landmark.y * h), h - 1)
                    cv2.circle(frame, (x_pixel, y_pixel), 3, (0, 255, 0), -1)
                
                # Draw connections
                connections = [
                    (0, 1), (1, 2), (2, 3), (3, 4),
                    (0, 5), (5, 6), (6, 7), (7, 8),
                    (0, 9), (9, 10), (10, 11), (11, 12),
                    (0, 13), (13, 14), (14, 15), (15, 16),
                    (0, 17), (17, 18), (18, 19), (19, 20),
                ]
                
                for start, end in connections:
                    start_pos = (min(int(hand_landmarks[start].x * w), w - 1),
                               min(int(hand_landmarks[start].y * h), h - 1))
                    end_pos = (min(int(hand_landmarks[end].x * w), w - 1),
                             min(int(hand_landmarks[end].y * h), h - 1))
                    cv2.line(frame, start_pos, end_pos, (0, 255, 0), 2)
                
                # Get hand position (middle finger base)
                hand_x = hand_landmarks[9].x
                hand_y = hand_landmarks[9].y
                
                # Store position history
                prev_positions.append((hand_x, hand_y))
                
                # ===== FINGER DETECTION =====
                # Check which fingers are extended
                # Each finger's tip should be LOWER (higher y value) than its PIP joint when folded
                # When extended, tip is HIGHER (lower y value) than PIP
                
                # Index finger: 8(tip) vs 6(PIP)
                index_extended = hand_landmarks[8].y < hand_landmarks[6].y
                
                # Middle finger: 12(tip) vs 10(PIP)  
                middle_extended = hand_landmarks[12].y < hand_landmarks[10].y
                
                # Ring finger: 16(tip) vs 14(PIP)
                ring_extended = hand_landmarks[16].y < hand_landmarks[14].y
                
                # Pinky: 20(tip) vs 18(PIP)
                pinky_extended = hand_landmarks[20].y < hand_landmarks[18].y
                
                # Thumb: 4(tip) vs 2(PIP)
                thumb_extended = hand_landmarks[4].y < hand_landmarks[2].y
                
                fingers_count = sum([index_extended, middle_extended, ring_extended, pinky_extended, thumb_extended])
                
                current_time = time.time()
                
                # ===== PALM OPEN (Play/Pause) =====
                if fingers_count >= 4 and current_time - gesture_time > 1.0:
                    print(f"[PALM OPEN] Fingers extended: {fingers_count}/5 -> PLAY/PAUSE")
                    cv2.putText(frame, "PLAY/PAUSE!", (w//2 - 150, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
                    pyautogui.press('space')
                    gesture_time = current_time
                    prev_positions.clear()
                    last_gesture = "palm"
                
                # ===== SWIPE DETECTION =====
                elif len(prev_positions) >= 5 and current_time - gesture_time > 1.0:
                    # Get movement vector
                    old_x, old_y = prev_positions[0]
                    new_x, new_y = prev_positions[-1]
                    
                    dx = new_x - old_x
                    dy = new_y - old_y
                    
                    # Only consider swipes if fingers are mostly closed (fist or pointing)
                    if fingers_count <= 2:
                        # Right swipe
                        if dx > 0.12 and abs(dy) < 0.05:
                            print(f"[SWIPE RIGHT] Distance: {dx:.3f} -> NEXT VIDEO")
                            cv2.putText(frame, "NEXT VIDEO!", (w//2 - 150, 80),
                                        cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 4)
                            pyautogui.hotkey('shift', 'n')
                            gesture_time = current_time
                            prev_positions.clear()
                            last_gesture = "swipe_right"
                        
                        # Left swipe
                        elif dx < -0.12 and abs(dy) < 0.05:
                            print(f"[SWIPE LEFT] Distance: {-dx:.3f} -> PREVIOUS VIDEO")
                            cv2.putText(frame, "PREVIOUS VIDEO!", (w//2 - 150, 80),
                                        cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 4)
                            pyautogui.hotkey('shift', 'p')
                            gesture_time = current_time
                            prev_positions.clear()
                            last_gesture = "swipe_left"
                
                # Display debug info
                cv2.putText(frame, f"Fingers: {fingers_count}/5", (10, 200),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
                
                finger_state = f"I:{int(index_extended)} M:{int(middle_extended)} R:{int(ring_extended)} P:{int(pinky_extended)} T:{int(thumb_extended)}"
                cv2.putText(frame, finger_state, (10, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 1)
                
                if len(prev_positions) >= 2:
                    old_x, old_y = prev_positions[0]
                    new_x, new_y = prev_positions[-1]
                    dx = new_x - old_x
                    cv2.putText(frame, f"Movement X: {dx:.3f}", (10, 280),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        
        except Exception as e:
            print(f"Detection error: {e}")
    
    # Display UI
    cv2.putText(frame, "Gesture YouTube Control", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    cv2.putText(frame, "OPEN PALM = Play/Pause | SWIPE = Next/Previous", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, "Press ESC to exit", (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
    cv2.putText(frame, "Status: HAND DETECTION ACTIVE", (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
    
    cv2.imshow("Gesture YouTube Control", frame)
    
    if cv2.waitKey(1) & 0xFF == 27:
        print("\nExiting...")
        break

cap.release()
cv2.destroyAllWindows()
print("Done!")
