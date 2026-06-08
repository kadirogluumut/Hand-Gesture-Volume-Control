import cv2
import time
import numpy as np
import math
import mediapipe as mp
import os

wCam, hCam = 640, 480

cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)
pTime = 0

mpHands = mp.solutions.hands
hands = mpHands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mpDraw = mp.solutions.drawing_utils

minVol, maxVol = 0, 100
vol, volBar, volPer = 0, 400, 0
last_vol = -1

# PERFORMANCE OPTIMIZATION: Cooldown to prevent osascript from lagging the main frame loop
last_command_time = 0
command_cooldown = 0.1  # Limit volume updates to a maximum of 10 times per second

while True:
    success, img = cap.read()
    if not success:
        print("Error: Failed to capture image from camera.")
        break

    # Flip the image horizontally for a natural mirror effect
    img = cv2.flip(img, 1)

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    lmList = []
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)
            for id, lm in enumerate(handLms.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy])

    if len(lmList) != 0:
        # Coordinates for Thumb tip (4) and Index finger tip (8)
        x1, y1 = lmList[4][1], lmList[4][2]
        x2, y2 = lmList[8][1], lmList[8][2]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
        cv2.circle(img, (x2, y2), 15, (255, 0, 255), cv2.FILLED)
        cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
        cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)

        length = math.hypot(x2 - x1, y2 - y1)

        # Distance mapping (Ideal range for camera distance is 15-200 pixels)
        vol = np.interp(length, [15, 200], [minVol, maxVol])
        volBar = np.interp(length, [15, 200], [400, 150])
        volPer = np.interp(length, [15, 200], [0, 100])

        current_vol = int(vol)
        current_time = time.time()

        # Execute macOS AppleScript only when volume changes and cooldown expires
        if current_vol != last_vol and (current_time - last_command_time > command_cooldown):
            os.system(f"osascript -e 'set volume output volume {current_vol}'")
            last_vol = current_vol
            last_command_time = current_time

        if length < 15:
            cv2.circle(img, (cx, cy), 15, (0, 255, 0), cv2.FILLED)

    # User Interface (Volume Bar Visuals)
    cv2.rectangle(img, (50, 150), (85, 400), (255, 0, 0), 3)
    cv2.rectangle(img, (50, int(volBar)), (85, 400), (255, 0, 0), cv2.FILLED)
    cv2.putText(img, f'{int(volPer)} %', (40, 450), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 0, 0), 3)

    # FPS Calculation
    cTime = time.time()
    fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (40, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 0, 0), 3)

    cv2.imshow("macOS Hand Gesture Volume Control", img)

    # Press 'q' to exit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
cv2.waitKey(1)  # Ensures seamless OpenCV window closure on macOS platforms
