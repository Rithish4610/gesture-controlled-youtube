import cv2
import pyautogui
import time
import numpy as np

try:
    # Import MediaPipe tasks API
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    from mediapipe.framework.formats import landmark_pb2
    import mediapipe as mp
    
    MEDIAPIPE_WORKS = False
    
    # Try to create hand landmarker
    try:
        base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
        options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
        detector = vision.HandLandmarker.create_from_options(options)
        MEDIAPIPE_WORKS = True
        print("✓ Hand Landmarker loaded successfully")
    except Exception as e:
        print(f"Hand Landmarker not available: {e}")
        print("Trying alternative method...")
        
        # Try direct solutions import as fallback
        try:
            from mediapipe.python.solutions import hands as mp_hands
            from mediapipe.python.solutions import drawing_utils as mp_draw
            hands = mp_hands.Hands(
                max_num_hands=1,
                static_image_mode=False,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.5
            )
            MEDIAPIPE_WORKS = True
            print("✓ Using MediaPipe solutions module")
        except:
            print("MediaPipe hand detection not available")
            MEDIAPIPE_WORKS = False
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("ERROR: Webcam not detected! Check if camera is connected.")
        print("Make sure your webcam is plugged in and not in use by another application.")
        exit()
    
    print("✓ Webcam initialized successfully")
    print("Window 'Gesture YouTube Control' should appear on your screen.")
    print("Press ESC to exit.")
    
    prev_x = None
    gesture_time = 0
    frame_count = 0
    
    while True:
        success, img = cap.read()
        
        if not success:
            print("Error: Failed to read from webcam")
            break
        
        # Flip the image horizontally for a mirror effect
        img = cv2.flip(img, 1)
        
        if MEDIAPIPE_WORKS:
            # Convert BGR to RGB for MediaPipe
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Detect hands
            try:
                result = hands.process(rgb)
                
                if result.multi_hand_landmarks:
                    for hand in result.multi_hand_landmarks:
                        # Draw hand landmarks
                        mp_draw.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)
                        
                        landmarks = hand.landmark
                        x = landmarks[8].x  # index finger tip
                        
                        # Check if fingers are open (extended upward)
                        thumb_open = landmarks[4].y < landmarks[3].y
                        index_open = landmarks[8].y < landmarks[6].y
                        middle_open = landmarks[12].y < landmarks[10].y
                        ring_open = landmarks[16].y < landmarks[14].y
                        pinky_open = landmarks[20].y < landmarks[18].y
                        
                        # Count open fingers
                        open_fingers = sum([thumb_open, index_open, middle_open, ring_open, pinky_open])
                        
                        # ✋ Open Palm (all 5 fingers) → Play / Pause
                        if open_fingers >= 4 and time.time() - gesture_time > 1:
                            print("🎬 Play/Pause (Open Palm)")
                            pyautogui.press('space')
                            gesture_time = time.time()
                        
                        # 👉 Swipe Right → Next Video
                        if prev_x and x - prev_x > 0.1 and time.time() - gesture_time > 1:
                            print("⏭️  Next Video (Swipe Right)")
                            pyautogui.hotkey('shift', 'n')
                            gesture_time = time.time()
                            prev_x = x
                        
                        # 👈 Swipe Left → Previous Video
                        elif prev_x and prev_x - x > 0.1 and time.time() - gesture_time > 1:
                            print("⏮️  Previous Video (Swipe Left)")
                            pyautogui.hotkey('shift', 'p')
                            gesture_time = time.time()
                            prev_x = x
                        else:
                            prev_x = x
            except Exception as e:
                print(f"Error in hand detection: {e}")
        else:
            # If MediaPipe doesn't work, at least show the webcam feed
            pass
        
        # Add text overlay
        cv2.putText(img, "Gesture YouTube Control", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(img, "Press ESC to exit", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Display the frame
        cv2.imshow("Gesture YouTube Control", img)
        
        # Press ESC to exit
        if cv2.waitKey(1) & 0xFF == 27:
            print("Exiting...")
            break
        
        frame_count += 1

except Exception as e:
    print(f"Error: {e}")
    print("Make sure all required packages are installed:")
    print("  pip install opencv-python mediapipe pyautogui")

finally:
    # Clean up
    if 'cap' in locals():
        cap.release()
    cv2.destroyAllWindows()
    print("Done!")
