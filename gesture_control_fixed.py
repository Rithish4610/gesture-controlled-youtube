import cv2
import pyautogui
import time
import numpy as np

try:
    # Import MediaPipe
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    import mediapipe as mp
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("ERROR: Webcam not detected!")
        exit()
    
    print("✓ Webcam initialized")
    print("Initializing hand detection...")
    
    # Try to use solutions from mediapipe.python
    try:
        # Direct import from python submodule
        from mediapipe.python.solutions import hands
        from mediapipe.python.solutions import drawing_utils
        
        hand_detector = hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        print("✓ Hand detector loaded successfully!")
        HAND_DETECTION_READY = True
        
    except ImportError as e:
        print(f"Warning: {e}")
        print("Hand detection may not work properly")
        HAND_DETECTION_READY = False
    
    prev_x = None
    gesture_time = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("Error reading frame")
            break
        
        # Mirror the frame
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        
        if HAND_DETECTION_READY:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect hands
            results = hand_detector.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks
                    drawing_utils.draw_landmarks(
                        frame,
                        hand_landmarks,
                        hands.HAND_CONNECTIONS
                    )
                    
                    # Get hand position (index finger tip)
                    index_tip = hand_landmarks.landmark[8]
                    x = index_tip.x
                    y = index_tip.y
                    
                    # Get finger states
                    thumb_tip = hand_landmarks.landmark[4].y
                    thumb_pip = hand_landmarks.landmark[3].y
                    
                    index_tip_y = hand_landmarks.landmark[8].y
                    index_pip = hand_landmarks.landmark[6].y
                    
                    middle_tip = hand_landmarks.landmark[12].y
                    middle_pip = hand_landmarks.landmark[10].y
                    
                    ring_tip = hand_landmarks.landmark[16].y
                    ring_pip = hand_landmarks.landmark[14].y
                    
                    pinky_tip = hand_landmarks.landmark[20].y
                    pinky_pip = hand_landmarks.landmark[18].y
                    
                    # Check if each finger is extended
                    thumb_extended = thumb_tip < thumb_pip
                    index_extended = index_tip_y < index_pip
                    middle_extended = middle_tip < middle_pip
                    ring_extended = ring_tip < ring_pip
                    pinky_extended = pinky_tip < pinky_pip
                    
                    # Count extended fingers
                    fingers_extended = sum([
                        thumb_extended, index_extended, middle_extended, 
                        ring_extended, pinky_extended
                    ])
                    
                    current_time = time.time()
                    
                    # ✋ Open Palm (all fingers extended) → Play/Pause
                    if fingers_extended >= 4 and current_time - gesture_time > 1.0:
                        print("👐 PLAY/PAUSE - Open Palm detected")
                        pyautogui.press('space')
                        gesture_time = current_time
                    
                    # 👉 Swipe Right → Next Video
                    elif prev_x is not None and x - prev_x > 0.08 and current_time - gesture_time > 1.0:
                        print("▶️  NEXT VIDEO - Swipe Right detected")
                        pyautogui.hotkey('shift', 'n')
                        gesture_time = current_time
                    
                    # 👈 Swipe Left → Previous Video  
                    elif prev_x is not None and prev_x - x > 0.08 and current_time - gesture_time > 1.0:
                        print("◀️  PREVIOUS VIDEO - Swipe Left detected")
                        pyautogui.hotkey('shift', 'p')
                        gesture_time = current_time
                    
                    prev_x = x
        
        # Display instructions
        cv2.putText(frame, "Gesture Control - Press ESC to exit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, "Open Hand = Play/Pause | Swipe = Next/Previous", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        
        if HAND_DETECTION_READY:
            cv2.putText(frame, "Hand Detection: ACTIVE", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        else:
            cv2.putText(frame, "Hand Detection: INACTIVE", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
        
        # Show frame
        cv2.imshow("Gesture YouTube Control", frame)
        
        # Exit on ESC
        if cv2.waitKey(1) & 0xFF == 27:
            print("\nExiting...")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Done!")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
