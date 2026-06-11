"""
train_stress.py
---------------
Run this file ONCE from your terminal to fine-tune BERT on Dreaddit.
It will save the trained model to ./saved_models/stress_bert/

How to run:
    python train_stress.py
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

# ── 1. Load Dreaddit from HuggingFace ──────────────────────────────────────
print("Loading Dreaddit dataset...")
dataset = load_dataset("andreagasparini/dreaddit")
# dataset has: dataset["train"] and dataset["test"]
# Each sample has "text" and "label" (0 = no stress, 1 = stress)

# ── 2. Load BERT tokenizer ─────────────────────────────────────────────────
print("Loading BERT tokenizer...")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# ── 3. Tokenize the dataset ────────────────────────────────────────────────
def tokenize_function(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128,
    )

print("Tokenizing dataset...")
tokenized = dataset.map(tokenize_function, batched=True)

# Rename "label" to "labels" — HuggingFace Trainer expects "labels"
tokenized = tokenized.rename_column("label", "labels")

# Tell the dataset to return PyTorch tensors
tokenized.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "labels"]
)

# ── 4. Load BERT model for binary classification ───────────────────────────
print("Loading BERT model...")
model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2   # 2 classes: no stress (0), stress (1)
)

# ── 5. Define evaluation metrics ──────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)
    acc = accuracy_score(labels, predictions)
    f1  = f1_score(labels, predictions, average="weighted")
    return {"accuracy": acc, "f1": f1}

# ── 6. Set training arguments ─────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir="./stress_checkpoints",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_dir="./logs_stress",
    logging_steps=50,
    # no_cuda=True,
)

# ── 7. Create Trainer and start training ──────────────────────────────────
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    compute_metrics=compute_metrics,
)

print("Starting training... (this may take 30-60 minutes)")
trainer.train()

# ── 8. Save the trained model and tokenizer ───────────────────────────────
save_path = "./saved_models/stress_bert"
os.makedirs(save_path, exist_ok=True)

print(f"Saving model to {save_path} ...")
trainer.save_model(save_path)
tokenizer.save_pretrained(save_path)

print("Done! Stress model saved.")