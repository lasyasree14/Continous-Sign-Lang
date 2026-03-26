import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)
FEATURE_SIZE = 21 * 3 * 2

def extract_frame_landmarks(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    frame_landmarks = np.zeros(FEATURE_SIZE)
    if result.multi_hand_landmarks:
        for hand_idx, hand in enumerate(result.multi_hand_landmarks[:2]):
            coords = []
            for lm in hand.landmark:
                coords.extend([lm.x, lm.y, lm.z])
            start = hand_idx * 63
            frame_landmarks[start:start + 63] = coords
    return frame_landmarks, result.multi_hand_landmarks

def draw_landmarks(frame, multi_hand_landmarks):
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    if multi_hand_landmarks:
        for hand_lm in multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, hand_lm,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )
    return frame