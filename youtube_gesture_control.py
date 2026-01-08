import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import time
import math

# Since MediaPipe 0.10+ uses tasks, we'll use the vision API
# We need a hand landmarker task file, let's use a simpler approach with hand detection
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, static_image_mode=False, min_detection_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Webcam not detected! Check if camera is connected.")
    exit()
print("✓ Webcam initialized successfully")
prev_x = None
gesture_time = 0

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)

            landmarks = hand.landmark
            x = landmarks[8].x  # index finger tip

            fingers = [
                landmarks[8].y < landmarks[6].y,
                landmarks[12].y < landmarks[10].y,
                landmarks[16].y < landmarks[14].y,
                landmarks[20].y < landmarks[18].y
            ]

            # ✋ Open Palm → Play / Pause
            if all(fingers) and time.time() - gesture_time > 1:
                pyautogui.press('space')
                gesture_time = time.time()

            # 👉 Swipe Right → Next Video
            if prev_x and x - prev_x > 0.15:
                pyautogui.hotkey('shift', 'n')
                gesture_time = time.time()

            # 👈 Swipe Left → Previous Video
            if prev_x and prev_x - x > 0.15:
                pyautogui.hotkey('shift', 'p')
                gesture_time = time.time()

            prev_x = x

    cv2.imshow("Gesture YouTube Control", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
