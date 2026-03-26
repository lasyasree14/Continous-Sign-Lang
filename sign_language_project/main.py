import cv2
import numpy as np
import json
import onnxruntime as ort
from collections import deque
from deep_translator import GoogleTranslator
from gtts import gTTS
import os
import threading
from utils import extract_frame_landmarks, draw_landmarks

# Test webcam indices
for i in range(3):
    cap_test = cv2.VideoCapture(i)
    if cap_test.isOpened():
        print(f"Webcam found at index {i}")
        cap_test.release()
    else:
        print(f"No webcam at index {i}")

# ── Load ONNX model ──
print("Loading model...")
session = ort.InferenceSession("model/sign_model_cpu.onnx")
input_name = session.get_inputs()[0].name

with open("model/word_to_idx.json", "r") as f:
    word_to_idx = json.load(f)
idx_to_word = {v: k for k, v in word_to_idx.items()}
mean = np.load("model/norm_mean.npy")
std  = np.load("model/norm_std.npy")
print(f"Model loaded! {len(idx_to_word)} signs")

# ── Settings ──
WINDOW_SIZE  = 30
SLIDE_STEP   = 15
CONFIDENCE   = 0.40      # lowered for better detection
WEBCAM_INDEX = 1         # change to 0 if webcam not detected
LANGUAGES    = ["te", "hi", "ta", "fr", "es"]
LANG_NAMES   = {"te":"Telugu","hi":"Hindi","ta":"Tamil",
                "fr":"French","es":"Spanish"}

# ── State ──
window         = deque(maxlen=WINDOW_SIZE)
detected_signs = []
sentence       = ""
translated     = ""
last_sign      = ""
speaking       = False
lang_idx       = 0
TARGET_LANG    = LANGUAGES[lang_idx]
frame_count    = 0
current_sign   = ""
current_conf   = 0.0

def normalize(x):
    return (x - mean) / std

def predict_sign(frames):
    arr = np.array(frames, dtype=np.float32)
    arr = normalize(arr)
    arr = arr.reshape(1, 30, 126)
    pred = session.run(None, {input_name: arr})[0][0]
    top3_idx = np.argsort(pred)[::-1][:3]
    top_idx  = top3_idx[0]
    top3 = [(idx_to_word.get(i, "?"), float(pred[i])) for i in top3_idx]

    # Print to CMD every prediction
    print(f"Top 3: {top3[0][0]}({top3[0][1]*100:.0f}%) | "
          f"{top3[1][0]}({top3[1][1]*100:.0f}%) | "
          f"{top3[2][0]}({top3[2][1]*100:.0f}%)")

    return idx_to_word.get(top_idx, "unknown"), float(pred[top_idx]), top3

def translate_and_speak(text, lang):
    global speaking, translated
    speaking = True
    try:
        translated = GoogleTranslator(source='en', target=lang).translate(text)
        print(f"Translated: {translated}")
        tts = gTTS(text=translated, lang=lang, slow=False)
        tts.save("output.mp3")
        os.system("start output.mp3")  # Windows
    except Exception as e:
        print(f"Translation error: {e}")
    speaking = False

def form_sentence(signs):
    if not signs: return ""
    result = [signs[0]]
    for s in signs[1:]:
        if s != result[-1]:
            result.append(s)
    return " ".join(result)

# ── Webcam ──
cap = cv2.VideoCapture(WEBCAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print(f"Webcam {WEBCAM_INDEX} not found! Trying index 0...")
    cap = cv2.VideoCapture(0)

print("\nControls:")
print("  SPACE = translate + speak")
print("  C     = clear sentence")
print("  L     = cycle language")
print("  Q     = quit\n")

top3_display = []

while True:
    ret, frame = cap.read()
    if not ret:
        print("Webcam error! Check connection.")
        break

    frame = cv2.flip(frame, 1)
    landmarks, raw_lm = extract_frame_landmarks(frame)
    frame = draw_landmarks(frame, raw_lm)
    window.append(landmarks)
    frame_count += 1

    # ── Predict every SLIDE_STEP frames ──
    if len(window) == WINDOW_SIZE and frame_count % SLIDE_STEP == 0:
        sign, conf, top3 = predict_sign(list(window))
        top3_display = top3
        if conf >= CONFIDENCE:
            current_sign = sign
            current_conf = conf
            if sign != last_sign:
                detected_signs.append(sign)
                last_sign = sign
                sentence = form_sentence(detected_signs)
                print(f"Detected: {sign} ({conf*100:.1f}%)")

    # ── UI ──
    h, w = frame.shape[:2]

    # Dark panel at bottom
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h-220), (w, h), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # Top 3 predictions
    for i, (word, conf) in enumerate(top3_display):
        bar_len = int(conf * 200)
        color = (0,255,0) if i == 0 else (0,200,200)
        cv2.rectangle(frame, (20, h-215+i*35),
                      (20+bar_len, h-200+i*35), color, -1)
        cv2.putText(frame, f"{i+1}. {word} ({conf*100:.0f}%)",
                    (230, h-202+i*35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    # Sentence
    cv2.putText(frame, f"Sentence: {sentence[-55:]}",
                (20, h-100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)

    # Translation
    if translated:
        cv2.putText(frame,
                    f"{LANG_NAMES.get(TARGET_LANG,'')}: {translated[-55:]}",
                    (20, h-60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,215,255), 2)

    # Controls bar
    cv2.putText(frame,
                f"Lang:{LANG_NAMES.get(TARGET_LANG,'')} | "
                f"SPACE=speak  C=clear  L=lang  Q=quit",
                (20, h-20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1)

    # Hand indicator
    color = (0,255,0) if raw_lm else (0,0,255)
    cv2.circle(frame, (w-30, 30), 12, color, -1)
    cv2.putText(frame, "Hand OK" if raw_lm else "No Hand",
                (w-160, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("Sign Language Recognition", frame)
    cv2.setWindowProperty("Sign Language Recognition", cv2.WND_PROP_TOPMOST, 1)

    key = cv2.waitKey(10) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        detected_signs.clear()
        sentence = translated = last_sign = current_sign = ""
        top3_display = []
        print("Cleared!")
    elif key == ord('l'):
        lang_idx    = (lang_idx + 1) % len(LANGUAGES)
        TARGET_LANG = LANGUAGES[lang_idx]
        print(f"Language: {LANG_NAMES.get(TARGET_LANG)}")
    elif key == ord(' '):
        if sentence and not speaking:
            t = threading.Thread(
                target=translate_and_speak,
                args=(sentence, TARGET_LANG)
            )
            t.daemon = True
            t.start()

cap.release()
cv2.destroyAllWindows()