"""
models/emotion_model.py
-----------------------
This file is imported by app.py.
It loads the already-trained emotion model from ./saved_models/emotion_bert/
and exposes predict_emotion(text) for Flask to call.

IMPORTANT: Run train_emotion.py first before running Flask,
otherwise the ./saved_models/emotion_bert/ folder won't exist yet.
"""
import torch
from transformers import BertTokenizer, BertForSequenceClassification

# The 28 GoEmotions labels — must match the order used during training
EMOTION_LABELS = [
    "admiration", "amusement", "anger", "annoyance",
    "approval", "caring", "confusion", "curiosity",
    "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude",
    "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness",
    "surprise", "neutral"
]

# Module-level variables — loaded once when Flask starts
_emotion_tokenizer = None
_emotion_model = None


def load_emotion_model():
    """Load the model from disk into memory. Called automatically on first prediction."""
    global _emotion_tokenizer, _emotion_model

    if _emotion_model is not None:
        return  # Already loaded, skip

    import sys, os
    base = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base, "saved_models", "emotion_bert")
    print(f"[Emotion Model] Loading from {model_path} ...")

    _emotion_tokenizer = BertTokenizer.from_pretrained(str(model_path), local_files_only=True)
    _emotion_model = BertForSequenceClassification.from_pretrained(str(model_path), local_files_only=True)
    _emotion_model.eval()  # Set to inference mode

    print("[Emotion Model] Loaded successfully.")


def predict_emotion(text: str) -> dict:
    """
    Takes a plain text string and returns an emotion prediction dict.

    Parameters:
        text (str): The student's input text

    Returns:
        dict: {
            "label":      one of the 28 GoEmotions labels (e.g. "sadness"),
            "confidence": float (0.0 - 100.0),
            "top3":       list of top 3 emotions with their confidence scores
        }

    Example:
        predict_emotion("I can't stop worrying about my grades")
        → {
            "label": "nervousness",
            "confidence": 81.2,
            "top3": [
                {"emotion": "nervousness", "score": 81.2},
                {"emotion": "fear",        "score": 10.4},
                {"emotion": "sadness",     "score": 5.1}
            ]
          }
    """
    load_emotion_model()  # Load if not already loaded

    # Tokenize the input text into BERT format
    inputs = _emotion_tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    )

    # Run inference
    with torch.no_grad():
        outputs = _emotion_model(**inputs)
        logits = outputs.logits

    # Convert logits to probabilities
    probabilities = torch.softmax(logits, dim=1)[0].tolist()

    # Get the top predicted class
    predicted_index = int(torch.argmax(logits, dim=1))

    # Build top-3 list for richer output
    indexed_probs = sorted(
        enumerate(probabilities), key=lambda x: x[1], reverse=True
    )
    top3 = [
        {"emotion": EMOTION_LABELS[i], "score": round(p * 100, 1)}
        for i, p in indexed_probs[:3]
    ]

    return {
        "label":      EMOTION_LABELS[predicted_index],
        "confidence": round(probabilities[predicted_index] * 100, 1),
        "top3":       top3
    }