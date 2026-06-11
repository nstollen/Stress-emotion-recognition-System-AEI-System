"""
models/stress_model.py
----------------------
This file is imported by app.py.
It loads the already-trained stress model from ./saved_models/stress_bert/
and exposes predict_stress(text) for Flask to call.

IMPORTANT: Run train_stress.py first before running Flask,
otherwise the ./saved_models/stress_bert/ folder won't exist yet.
"""
import torch
from transformers import BertTokenizer, BertForSequenceClassification

# Module-level variables — loaded once when Flask starts, reused on every request
_stress_tokenizer = None
_stress_model = None


def load_stress_model():
    """Load the model from disk into memory. Called automatically on first prediction."""
    global _stress_tokenizer, _stress_model

    if _stress_model is not None:
        return  # Already loaded, skip

    import sys, os
    base = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base, "saved_models", "stress_bert")
    print(f"[Stress Model] Loading from {model_path} ...")

    _stress_tokenizer = BertTokenizer.from_pretrained(str(model_path), local_files_only=True)
    _stress_model = BertForSequenceClassification.from_pretrained(str(model_path), local_files_only=True)
    _stress_model.eval()  # Set to inference mode (disables dropout etc.)

    print("[Stress Model] Loaded successfully.")


def predict_stress(text: str) -> dict:
    """
    Takes a plain text string and returns a stress prediction dict.

    Parameters:
        text (str): The student's input text

    Returns:
        dict: {
            "label":      "Stressed" or "Not Stressed",
            "level":      "High" or "Low",
            "confidence": float (0.0 - 100.0)
        }

    Example:
        predict_stress("I have 3 exams and I can't sleep")
        → {"label": "Stressed", "level": "High", "confidence": 94.3}
    """
    load_stress_model()  # Load if not already loaded

    # Tokenize the input text into BERT format
    inputs = _stress_tokenizer(
        text,
        return_tensors="pt",   # Return PyTorch tensors
        padding=True,
        truncation=True,
        max_length=128
    )

    # Run inference — no need to compute gradients for prediction
    with torch.no_grad():
        outputs = _stress_model(**inputs)
        logits = outputs.logits  # Raw scores before softmax

    # Convert logits to probabilities
    probabilities = torch.softmax(logits, dim=1)[0].tolist()

    # Get the predicted class index (0 or 1)
    predicted_index = int(torch.argmax(logits, dim=1))

    label_map = {0: "Not Stressed", 1: "Stressed"}
    level_map = {0: "Low",          1: "High"}

    return {
        "label":      label_map[predicted_index],
        "level":      level_map[predicted_index],
        "confidence": round(probabilities[predicted_index] * 100, 1)
    }