#     pip install -r requirements.txt
import time
import webbrowser

import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

# --------- SETTINGS ---------
MODEL_PATH = "better_emotion_model.h5"
IMG_SIZE = 48
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Color map for better UI aesthetics (BGR format)
EMOTION_COLORS = {
    "happy": (0, 255, 0),  # Bright Green
    "sad": (255, 100, 0),  # Light Blue
    "angry": (0, 0, 255),  # Bright Red
    "surprise": (0, 255, 255),  # Yellow
    "fear": (0, 165, 255),  # Orange
    "neutral": (200, 200, 200),  # Light Gray
    "disgust": (128, 0, 128),  # Purple
}

# Spotify search queries
emotion_to_query = {
    "angry": "rock metal songs",
    "disgust": "chill vibes",
    "fear": "calm relaxing songs",
    "happy": "happy upbeat songs",
    "sad": "sad emotional songs",
    "surprise": "party hits",
    "neutral": "lofi chill beats",
}

# # Mapping index to emotion (ensure it matches your training classes order)
# emotion_labels = ["angry","disgust","fear","happy","sad","surprise","neutral"]
emotion_labels = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# --------- LOAD MODEL ---------
# Note: Ensure MODEL_PATH exists or this line will cause an error.
try:
    model = load_model(MODEL_PATH)
except:
    print(
        f"WARNING: Could not load model from {MODEL_PATH}. Emotion detection will not function."
    )
    model = None

# --------- MEDIA PIPE HANDS ---------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# --------- STATE VARIABLES ---------
paused = False  # True if detection paused
last_emotion = None
cooldown = 2  # seconds to prevent multiple redirects
last_trigger_time = 0


# Helper function to draw text with a background for high contrast and padding (Modern Look)
def draw_bg_text(
    img,
    text,
    pos,
    color=(255, 255, 255),
    bg_color=(0, 0, 0),
    scale=1,
    thickness=2,
    padding=10,
    font=cv2.FONT_HERSHEY_DUPLEX,
):
    x, y = pos
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)

    # Draw background rectangle with padding
    cv2.rectangle(
        img,
        (x - padding, y - h - padding),
        (x + w + padding, y + padding - 5),
        bg_color,
        -1,
    )

    # Draw text
    cv2.putText(img, text, (x, y - 5), font, scale, color, thickness)

    return y - h - 5


# Helper function to draw only the corners of a bounding box (Modern Tracking Look)
def draw_corners(img, bbox, color, thickness=3, corner_length=25):
    x, y, w, h = bbox

    points = [
        ((x, y), (x + corner_length, y)),  # Top-Left Horizontal
        ((x, y), (x, y + corner_length)),  # Top-Left Vertical
        ((x + w, y), (x + w - corner_length, y)),  # Top-Right Horizontal
        ((x + w, y), (x + w, y + corner_length)),  # Top-Right Vertical
        ((x, y + h), (x + corner_length, y + h)),  # Bottom-Left Horizontal
        ((x, y + h), (x, y + h - corner_length)),  # Bottom-Left Vertical
        ((x + w, y + h), (x + w - corner_length, y + h)),  # Bottom-Right Horizontal
        ((x + w, y + h), (x + w, y + h - corner_length)),  # Bottom-Right Vertical
    ]

    for p1, p2 in points:
        cv2.line(img, p1, p2, color, thickness)


# --------- CAMERA ---------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("Show your palm to pause/resume or play Spotify. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # mirror
    height, width, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --------- HAND DETECTION ---------
    results = hands.process(rgb_frame)
    palm_detected = False
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            # Draw hands in a modern cyan color
            mp_draw.draw_landmarks(
                frame,
                handLms,
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(255, 255, 0), thickness=2, circle_radius=3),
                mp_draw.DrawingSpec(color=(255, 255, 0), thickness=2, circle_radius=3),
            )
            palm_detected = True

    # --------- EMOTION DETECTION ---------
    current_emotion = None
    if model:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for x, y, w, h in faces:
            # Prepare face for model
            face = gray[y : y + h, x : x + w]
            face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
            face = face.reshape(1, IMG_SIZE, IMG_SIZE, 1) / 255.0

            # Predict emotion
            pred = model.predict(face, verbose=0)[0]
            idx = np.argmax(pred)
            confidence = pred[idx]
            current_emotion = emotion_labels[idx]

            emotion_color = EMOTION_COLORS.get(current_emotion, (255, 255, 255))

            # --- Modern UI Element 1: Corner Bounding Box ---
            draw_corners(
                frame, (x, y, w, h), emotion_color, thickness=3, corner_length=25
            )

            # --- Modern UI Element 2: Confidence Bar & Label ---
            bar_h = 20
            bar_w_max = w

            # Draw black background bar area (gives a cleaner look)
            cv2.rectangle(
                frame, (x, y - bar_h - 5), (x + bar_w_max, y - 5), (0, 0, 0), -1
            )

            # Draw confidence foreground bar (color-coded fill)
            bar_w_current = int(bar_w_max * confidence)
            cv2.rectangle(
                frame, (x, y - bar_h - 5), (x + bar_w_current, y - 5), emotion_color, -1
            )

            # Draw emotion text and confidence score on top of the bar for integration
            text_x = x + 5
            text_y = y - 10

            # Label combines emotion and confidence score
            label_text = f"{current_emotion.upper()} ({confidence * 100:.1f}%)"

            cv2.putText(
                frame,
                label_text,
                (text_x, text_y),
                cv2.FONT_HERSHEY_DUPLEX,
                0.6,
                (255, 255, 255),
                1,
            )

    # --------- PALM LOGIC ---------
    current_time = time.time()

    # Check if a trigger action is currently possible
    trigger_ready = current_time - last_trigger_time > cooldown

    if palm_detected:
        if trigger_ready:
            # Flash a strong warning text when palm is detected and ready to trigger
            flash_color = (0, 255, 0) if not paused else (0, 0, 255)
            flash_text = "PAUSE & PLAY MUSIC" if not paused else "RESUMING DETECTION"

            # --- Modern UI Element 3: Action Indicator (Larger, Bolder Text) ---
            # Draw prominent, centered, high-contrast action message
            if int(current_time * 5) % 2 == 0:  # Simple pulse effect
                draw_bg_text(
                    frame,
                    flash_text,
                    (width // 2 - 250, height - 50),
                    flash_color,
                    (0, 0, 0),
                    1.8,
                    3,
                    padding=15,
                )

            # Process the trigger
            last_trigger_time = current_time
            if not paused:
                # Pause detection and play song
                paused = True
                if current_emotion:
                    query = emotion_to_query[current_emotion]
                    print(f"Playing Spotify for emotion: {current_emotion}")
                    webbrowser.open(f"https://open.spotify.com/search/{query}")
                    last_emotion = current_emotion
            else:
                # Resume detection (do not redirect)
                paused = False
                print(f"Resumed detection. Last emotion: {last_emotion}")

    # --------- UI Status Display (Top Center) ---------
    if paused:
        state_text = (
            f"PAUSED | LAST MOOD: {last_emotion.upper() if last_emotion else 'NONE'}"
        )
        state_color = (0, 0, 255)  # Red for Paused
    else:
        state_text = "LIVE MOOD DJ ACTIVE"
        state_color = (0, 255, 0)  # Green for Active

    # Calculate position for top-center text
    (tw, th), _ = cv2.getTextSize(state_text, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)
    state_pos = (width // 2 - tw // 2, 35)

    # Draw status text with padding for a better look
    draw_bg_text(
        frame,
        state_text,
        state_pos,
        state_color,
        (0, 0, 0),
        0.8,
        2,
        padding=10,
        font=cv2.FONT_HERSHEY_DUPLEX,
    )

    # --------- Cooldown Visual Indicator (Top Left) ---------
    cooldown_elapsed = current_time - last_trigger_time
    cooldown_ratio = min(cooldown_elapsed / cooldown, 1.0)

    bar_x, bar_y = 10, 80
    bar_w, bar_h = 120, 10

    # Draw label for cooldown bar
    cv2.putText(
        frame,
        f"Trigger Ready: {cooldown_ratio * 100:.0f}%",
        (bar_x, bar_y - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
    )

    # Draw gray background bar
    cv2.rectangle(
        frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1
    )

    # Draw green foreground progress bar
    progress_w = int(bar_w * cooldown_ratio)
    cv2.rectangle(
        frame, (bar_x, bar_y), (bar_x + progress_w, bar_y + bar_h), (0, 255, 0), -1
    )

    # Show the final frame
    cv2.imshow("Mood Music DJ", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
