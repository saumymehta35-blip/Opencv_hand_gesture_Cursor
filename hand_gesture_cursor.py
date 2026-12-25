
import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
import time

# Screen dimensions
screen_width, screen_height = pyautogui.size()

# Webcam setup
cap = cv2.VideoCapture(0)

# MediaPipe hand detection
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# Cursor settings
smoothening = 5
ploc_x, ploc_y = 0, 0
cloc_x, cloc_y = 0, 0

clicking = False

while True:

    success, frame = cap.read()

    if not success:
        print("Cannot access webcam")
        break

    # Flip webcam image
    frame = cv2.flip(frame, 1)

    h, w, c = frame.shape

    # Convert image to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hand
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:

        for hand_landmarks in result.multi_hand_landmarks:

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Index finger tip
            index_finger = hand_landmarks.landmark[8]

            # Thumb tip
            thumb = hand_landmarks.landmark[4]

            x1 = int(index_finger.x * w)
            y1 = int(index_finger.y * h)

            x2 = int(thumb.x * w)
            y2 = int(thumb.y * h)

            # Draw index finger point
            cv2.circle(
                frame,
                (x1, y1),
                12,
                (255, 0, 255),
                cv2.FILLED
            )

            # Convert camera coordinates to screen coordinates
            screen_x = np.interp(
                x1,
                [100, w - 100],
                [0, screen_width]
            )

            screen_y = np.interp(
                y1,
                [100, h - 100],
                [0, screen_height]
            )

            # Smooth cursor movement
            cloc_x = ploc_x + (screen_x - ploc_x) / smoothening
            cloc_y = ploc_y + (screen_y - ploc_y) / smoothening

            # Move mouse cursor
            pyautogui.moveTo(
                int(cloc_x),
                int(cloc_y)
            )

            ploc_x, ploc_y = cloc_x, cloc_y

            # Calculate distance between thumb and index finger
            distance = math.hypot(x2 - x1, y2 - y1)

            # Left click gesture
            if distance < 35 and not clicking:
                pyautogui.click()
                clicking = True

            elif distance >= 35:
                clicking = False

            # Display information
            cv2.putText(
                frame,
                "Hand Gesture Cursor",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Move: Index Finger | Click: Pinch",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

    # Display webcam window
    cv2.imshow("Hand Gesture Controlled Cursor", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
hands.close()
cv2.destroyAllWindows()
