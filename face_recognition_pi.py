import os
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from datetime import datetime
from scipy.spatial.distance import cosine
from pymongo import MongoClient
from gpiozero import Button, Buzzer
from signal import pause
from fire_detection_light import detect_fire

# -----------------------------
# Config
# -----------------------------
KNOWN_FACES_DIR = "known_faces"
UNKNOWN_DIR = "unknown_faces"
FIRE_ALERTS_DIR = "fire_alerts"

os.makedirs(UNKNOWN_DIR, exist_ok=True)
os.makedirs(FIRE_ALERTS_DIR, exist_ok=True)

THRESHOLD = 0.45
SAVE_INTERVAL = 3.0
ACK_INTERVAL = 5.0
FIRE_SAVE_INTERVAL = 5.0

# -----------------------------
# MongoDB Atlas
# -----------------------------
MONGO_URI = "mongodb+srv://<username>:<password>@<cluster>.mongodb.net/"
USERNAME = "Prashant"  # specify user for logs
DB_NAME = "security"
COLLECTION = "alerts"

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
collection = db[COLLECTION]

# -----------------------------
# GPIO setup
# -----------------------------
button = Button(17)
buzzer = Buzzer(27)
armed = False

def toggle_armed():
    global armed
    armed = not armed
    print(f"[INFO] System {'ARMED' if armed else 'UNARMED'}")
    buzzer.on()
    cv2.waitKey(200)
    buzzer.off()

button.when_pressed = toggle_armed

# -----------------------------
# Load MobileFaceNet (TFLite)
# -----------------------------
interpreter = tf.lite.Interpreter(model_path="mobilefacenet.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def get_embedding(face_img):
    face_img = cv2.resize(face_img, (112, 112))
    face_img = np.expand_dims(face_img / 255.0, axis=0).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], face_img)
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]['index'])[0]

# -----------------------------
# Load known faces
# -----------------------------
def load_known_faces():
    known_embeddings, known_labels = [], []
    for person_name in os.listdir(KNOWN_FACES_DIR):
        person_dir = os.path.join(KNOWN_FACES_DIR, person_name)
        if not os.path.isdir(person_dir): continue
        for img_file in os.listdir(person_dir):
            path = os.path.join(person_dir, img_file)
            img = cv2.imread(path)
            if img is None: continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            embedding = get_embedding(img)
            known_embeddings.append(embedding)
            known_labels.append(person_name)
    return np.array(known_embeddings), known_labels

print("[INFO] Loading known faces...")
known_embeddings, known_labels = load_known_faces()
print(f"[INFO] Loaded {len(known_labels)} known faces.")

# -----------------------------
# Mediapipe Face Detection
# -----------------------------
mp_face = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)

# -----------------------------
# Recognition helper
# -----------------------------
def recognize_face(face_img):
    embedding = get_embedding(face_img)
    if len(known_embeddings) == 0:
        return "Unknown", None
    similarities = [1 - cosine(embedding, e) for e in known_embeddings]
    best_idx = int(np.argmax(similarities))
    best_score = similarities[best_idx]
    if best_score > (1 - THRESHOLD):
        return known_labels[best_idx], best_score
    else:
        return "Unknown", best_score

# -----------------------------
# Camera feed (RTSP or USB)
# -----------------------------
# For RTSP camera stream:
# cap = cv2.VideoCapture("rtsp://user:pass@<ip>:554/stream")
# For Pi camera or USB cam:
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("[ERROR] Camera not found.")
    exit()

print("[INFO] Starting surveillance. Press Ctrl+C to stop.")
last_save_time = 0
last_seen = {}
fire_last_save = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame.")
            break

        # -----------------------------
        # FIRE DETECTION
        # -----------------------------
        fire_detected = detect_fire(frame)
        if fire_detected:
            print("[ALERT] 🔥 Fire Detected!")
            buzzer.on()
            cv2.waitKey(1000)
            buzzer.off()
            if armed:
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                collection.insert_one({
                    "username": USERNAME,
                    "event": "Fire Detected",
                    "timestamp": ts
                })

        # -----------------------------
        # FACE DETECTION + RECOGNITION
        # -----------------------------
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mp_face.process(rgb)

        if results.detections:
            for det in results.detections:
                box = det.location_data.relative_bounding_box
                h, w, _ = frame.shape
                x1, y1 = int(box.xmin * w), int(box.ymin * h)
                x2, y2 = int((box.xmin + box.width) * w), int((box.ymin + box.height) * h)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                face_crop = frame[y1:y2, x1:x2]
                if face_crop.size == 0: continue

                name, score = recognize_face(face_crop)
                now = datetime.now().timestamp()

                if name == "Unknown":
                    if now - last_save_time > SAVE_INTERVAL:
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                        filename = os.path.join(UNKNOWN_DIR, f"unknown_{ts}.jpg")
                        cv2.imwrite(filename, face_crop)
                        print(f"[INFO] Unknown face saved: {filename}")
                        if armed:
                            buzzer.on()
                            cv2.waitKey(800)
                            buzzer.off()
                            collection.insert_one({
                                "username": USERNAME,
                                "event": "Unknown Face Detected",
                                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            })
                        last_save_time = now
                else:
                    if name not in last_seen or now - last_seen[name] > ACK_INTERVAL:
                        print(f"[INFO] 👋 Hello {name}! (confidence: {score:.2f})")
                        last_seen[name] = now

except KeyboardInterrupt:
    print("\n[INFO] Stopping camera...")

cap.release()
print("[INFO] Exiting...")
