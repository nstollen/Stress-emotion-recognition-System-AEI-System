"""
train_emotion.py
----------------
Run this file ONCE from your terminal to fine-tune BERT on GoEmotions.
It will save the trained model to ./saved_models/emotion_bert/

How to run:
    python train_emotion.py
"""

import os
import numpy as np
from datasets import load_dataset
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from sklearn.metrics import accuracy_score, f1_score

# ── 1. The 28 GoEmotions labels (simplified version) ──────────────────────
EMOTION_LABELS = [
    "admiration", "amusement", "anger", "annoyance",
    "approval", "caring", "confusion", "curiosity",
    "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude",
    "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness",
    "surprise", "neutral"
]
NUM_LABELS = len(EMOTION_LABELS)  # 28

# ── 2. Load GoEmotions dataset from HuggingFace ───────────────────────────
print("Loading GoEmotions dataset...")
dataset = load_dataset("go_emotions", "simplified")
# Splits: dataset["train"], dataset["validation"], dataset["test"]
# Each sample: "text" and "labels" (a list of ints, can be multiple emotions)

# ── 3. Load BERT tokenizer ─────────────────────────────────────────────────
print("Loading BERT tokenizer...")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# ── 4. Preprocess: tokenize + pick ONE label per sample ───────────────────
# GoEmotions is multi-label, but for simplicity we use the first label only.
# If the label list is empty, we default to 27 ("neutral").
def preprocess_function(batch):
    encodings = tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128,
    )
    # Pick the first label from each sample's label list
    encodings["labels"] = [
        lbl[0] if len(lbl) > 0 else 27
        for lbl in batch["labels"]
    ]
    return encodings

print("Tokenizing dataset...")
tokenized = dataset.map(preprocess_function, batched=True)
tokenized.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "labels"]
)

# ── 5. Load BERT model for 28-class classification ────────────────────────
print("Loading BERT model...")
model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=NUM_LABELS
)

# ── 6. Define evaluation metrics ──────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)
    acc = accuracy_score(labels, predictions)
    f1  = f1_score(labels, predictions, average="weighted")
    return {"accuracy": acc, "f1": f1}

# ── 7. Set training arguments ─────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir="./emotion_checkpoints",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_dir="./logs_emotion",
    logging_steps=50,
    # no_cuda=True,
)

# ── 8. Create Trainer and start training ──────────────────────────────────
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    compute_metrics=compute_metrics,
)

print("Starting training... (this may take 30-60 minutes)")
trainer.train()

# ── 9. Save the trained model and tokenizer ───────────────────────────────
save_path = "./saved_models/emotion_bert"
os.makedirs(save_path, exist_ok=True)

print(f"Saving model to {save_path} ...")
trainer.save_model(save_path)
tokenizer.save_pretrained(save_path)

print("Done! Emotion model saved.")