import cv2
import mediapipe as mp
import time
import numpy as np


mpHands = mp.solutions.hands
trackHands = mpHands.Hands(min_detection_confidence=0.7,
                           min_tracking_confidence=0.7)
mpDraw = mp.solutions.drawing_utils


modes = [None, "GRAY", "SEPIA", "INVERT", "SMOOTH"]
filter_index = 0


cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("Camera Error!")
    exit()

last_event = 0
delay = 1   

def use_filter(frame, mode):
    if mode == "GRAY":
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    elif mode == "SEPIA":
        sepia = np.array([[0.272, 0.534, 0.131],
                          [0.349, 0.686, 0.168],
                          [0.393, 0.769, 0.189]])
        tone = cv2.transform(frame, sepia)
        return np.clip(tone, 0, 255).astype(np.uint8)

    elif mode == "INVERT":
        return cv2.bitwise_not(frame)

    elif mode == "SMOOTH":
        return cv2.GaussianBlur(frame, (15, 15), 0)

    return frame



while True:
    ret, frame = cam.read()
    if not ret:
        print("Camera Feed Failed")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    handResult = trackHands.process(rgb)

    if handResult.multi_hand_landmarks:
        for lmSet in handResult.multi_hand_landmarks:
            mpDraw.draw_landmarks(frame, lmSet, mpHands.HAND_CONNECTIONS)

            tips_id = [
                mpHands.HandLandmark.THUMB_TIP,
                mpHands.HandLandmark.INDEX_FINGER_TIP,
                mpHands.HandLandmark.MIDDLE_FINGER_TIP,
                mpHands.HandLandmark.RING_FINGER_TIP,
                mpHands.HandLandmark.PINKY_TIP
            ]

            h, w, _ = frame.shape
            pos = {}

            for i in tips_id:
                px = lmSet.landmark[i].x * w
                py = lmSet.landmark[i].y * h
                pos[i] = (int(px), int(py))

            t_x, t_y = pos[mpHands.HandLandmark.THUMB_TIP]
            i_x, i_y = pos[mpHands.HandLandmark.INDEX_FINGER_TIP]
            m_x, m_y = pos[mpHands.HandLandmark.MIDDLE_FINGER_TIP]
            r_x, r_y = pos[mpHands.HandLandmark.RING_FINGER_TIP]
            p_x, p_y = pos[mpHands.HandLandmark.PINKY_TIP]

            now = time.time()

            
            if abs(t_x - i_x) < 30 and abs(t_y - i_y) < 30:
                if now - last_event > delay:
                    cv2.imwrite("snap_" + str(int(now)) + ".jpg", frame)
                    cv2.putText(frame, "Saved!", (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    last_event = now
                    print("Captured Photo\\")

            
            elif (
                abs(t_x - m_x) < 30 and abs(t_y - m_y) < 30 or
                abs(t_x - r_x) < 30 and abs(t_y - r_y) < 30 or
                abs(t_x - p_x) < 30 and abs(t_y - p_y) < 30
            ):
                if now - last_event > delay:
                    filter_index = (filter_index + 1) % len(modes)
                    last_event = now
                    print("Filter:", modes[filter_index])

    output = use_filter(frame, modes[filter_index])
    if modes[filter_index] == "GRAY":
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)

    cv2.imshow("Gesture Camera", output)

    if cv2.waitKey(1) & 0xFF == ord('x'):
        break

cam.release()
cv2.destroyAllWindows()
