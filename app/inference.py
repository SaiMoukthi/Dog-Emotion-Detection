"""
Inference helper for the Dog Emotion Classifier.
Loads the trained Keras model once and exposes a predict_emotion() function
that turns an image (bytes or file path) into emotion probabilities.
"""

import json
import os

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "dog_emotion_model.keras")
CLASS_INDICES_PATH = os.path.join(BASE_DIR, "models", "class_indices.json")

# Must match training/train.py IMG_SIZE
IMG_SIZE = (128, 128)

EMOJI = {
    "happy": "😄",
    "sad": "😢",
    "angry": "😠",
    "relaxed": "😌",
}

_model = None
_class_names = None


def _load():
    global _model, _class_names
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. "
                "Run `python training/train.py` first."
            )
        _model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASS_INDICES_PATH) as f:
            mapping = json.load(f)
        # keys are stringified ints in the JSON file
        _class_names = [mapping[str(i)] for i in range(len(mapping))]
    return _model, _class_names


def predict_emotion(image_source):
    """
    image_source: a file path (str), a file-like object, or raw bytes.
    Returns: dict with keys:
        "predicted_emotion": str
        "confidence": float (0-1)
        "probabilities": {emotion: float, ...}
        "emoji": str
    """
    model, class_names = _load()

    img = Image.open(image_source).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)

    preds = model.predict(arr, verbose=0)[0]
    probs = {class_names[i]: float(preds[i]) for i in range(len(class_names))}
    top_idx = int(np.argmax(preds))
    top_label = class_names[top_idx]

    return {
        "predicted_emotion": top_label,
        "confidence": float(preds[top_idx]),
        "probabilities": probs,
        "emoji": EMOJI.get(top_label, ""),
    }
