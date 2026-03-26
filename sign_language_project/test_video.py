import cv2
import numpy as np
import json
import os
import onnxruntime as ort
import mediapipe.python.solutions.hands as mp_hands_solution

# ── Load model ──
session = ort.InferenceSession("model/sign_model_cpu.onnx")
input_name = session.get_inputs()[0].name
mean = np.load("model/norm_mean.npy")
std  = np.load("model/norm_std.npy")

with open("model/word_to_idx.json", "r") as f:
    word_to_idx = json.load(f)
idx_to_word = {v: k for k, v in word_to_idx.items()}

hands = mp_hands_solution.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.3
)
FEATURE_SIZE = 126

def extract_landmarks(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    lm = np.zeros(FEATURE_SIZE)
    if result.multi_hand_landmarks:
        for idx, hand in enumerate(result.multi_hand_landmarks[:2]):
            coords = []
            for l in hand.landmark:
                coords.extend([l.x, l.y, l.z])
            lm[idx*63:(idx+1)*63] = coords
    return lm

# ── Test all videos ──
test_folder = r"C:\Users\USER\Downloads"
test_words  = ["yes", "no", "book", "drink", "help", "go", "walk", "who"]

correct = 0
total   = 0

for word in test_words:
    path = os.path.join(test_folder, f"test_{word}.mp4")
    if not os.path.exists(path):
        print(f"File not found: test_{word}.mp4 — skipping")
        continue

    total += 1
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(extract_landmarks(frame))
    cap.release()

    if len(frames) == 0:
        print(f"{word}: no frames!")
        continue

    if len(frames) >= 30:
        idx = np.linspace(0, len(frames)-1, 30, dtype=int)
        frames = [frames[i] for i in idx]
    else:
        frames += [np.zeros(FEATURE_SIZE)] * (30 - len(frames))

    arr = np.array(frames, dtype=np.float32)
    arr = (arr - mean) / std
    arr = arr.reshape(1, 30, 126)

    pred   = session.run(None, {input_name: arr})[0][0]
    top3   = np.argsort(pred)[::-1][:3]
    is_correct = idx_to_word[top3[0]] == word
    if is_correct:
        correct += 1

    print(f"\nActual: {word.upper():10s} → "
          f"Predicted: {idx_to_word[top3[0]]:10s} "
          f"({pred[top3[0]]*100:.1f}%) "
          f"{'✓ CORRECT' if is_correct else '✗ WRONG'}")
    print(f"  2nd: {idx_to_word[top3[1]]:10s} ({pred[top3[1]]*100:.1f}%)")
    print(f"  3rd: {idx_to_word[top3[2]]:10s} ({pred[top3[2]]*100:.1f}%)")

print(f"\n{'='*40}")
print(f"Results: {correct}/{total} correct ({correct/total*100:.0f}% accuracy)")
print(f"{'='*40}")