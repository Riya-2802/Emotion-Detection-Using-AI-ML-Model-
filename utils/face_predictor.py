import cv2
from fer import FER
import numpy as np
import base64
from io import BytesIO
from PIL import Image

# Global FER instance
detector = FER(mtcnn=True)

# Emotion mapping: FER → App standard
EMOTION_MAP = {
    "angry": "anger",
    "disgust": "fear",   # merged for simplicity
    "fear": "fear",
    "happy": "joy",
    "sad": "sadness",
    "surprise": "surprise",
    "neutral": "neutral"
}

def map_emotion_label(fer_label):
    """Maps FER label to app's emotion label."""
    return EMOTION_MAP.get(fer_label, "neutral")


def predict_emotion_from_face(image):
    """
    Accepts a BGR image (NumPy array), detects faces, returns:
    - top emotion string
    - confidence (0–1)
    - full mapped emotion probabilities (dict)
    """
    result = detector.detect_emotions(image)

    if result:
        emotions = result[0]["emotions"]

        # Map FER emotions to app-standard labels
        mapped_emotions = {}
        for fer_label, prob in emotions.items():
            app_label = map_emotion_label(fer_label)
            mapped_emotions[app_label] = max(mapped_emotions.get(app_label, 0), prob)

        top_emotion = max(mapped_emotions, key=mapped_emotions.get)
        confidence = mapped_emotions[top_emotion]

        return top_emotion, confidence, mapped_emotions

    return "No Face Detected", 0.0, {}


def predict_emotion_from_base64(base64_image):
    """
    Accepts a base64-encoded image, returns:
    - mapped top emotion
    - confidence (0–1)
    - full mapped emotion probabilities
    """
    try:
        if "," in base64_image:
            base64_image = base64_image.split(",")[1]

        img_bytes = base64.b64decode(base64_image)
        pil_img = Image.open(BytesIO(img_bytes)).convert("RGB")
        open_cv_image = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        result = detector.detect_emotions(open_cv_image)

        if result:
            emotions = result[0]["emotions"]
            # Map FER emotions to app-standard ones
            mapped_emotions = {}
            for fer_label, prob in emotions.items():
                app_label = map_emotion_label(fer_label)
                mapped_emotions[app_label] = max(mapped_emotions.get(app_label, 0), prob)

            top_emotion = max(mapped_emotions, key=mapped_emotions.get)
            confidence = mapped_emotions[top_emotion]
            return top_emotion, confidence, mapped_emotions

        return "No Face Detected", 0.0, {}

    except Exception as e:
        print("Error decoding image:", str(e))
        return "Error", 0.0, {}
