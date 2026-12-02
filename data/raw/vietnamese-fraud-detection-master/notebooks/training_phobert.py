"""
Vietnamese Fraud Detection — Fine-tune PhoBERT-base-v2
"""

# ──────────────────────────────────────────────────────────────
# CELL 1 — Setup
# ──────────────────────────────────────────────────────────────
# !pip install datasets -q

import os, json, numpy as np, pandas as pd, torch
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report
)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ──────────────────────────────────────────────────────────────
# CELL 2 — Load Data
# ──────────────────────────────────────────────────────────────
DATA_DIR = Path("/kaggle/input/vietnamese-fraud-detection")

train_df = pd.read_csv(DATA_DIR / "train_split.csv")
val_df   = pd.read_csv(DATA_DIR / "val_split.csv")
test_df  = pd.read_csv(DATA_DIR / "test.csv")
test_adv = pd.read_csv(DATA_DIR / "test_adversarial.csv")

LABELS = ["legitimate", "phishing", "scam_loan", "promotion"]
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for l, i in label2id.items()}

for name, df in [("train", train_df), ("val", val_df), ("test", test_df), ("test_adv", test_adv)]:
    counts = df['label'].value_counts().to_dict()
    print(f"{name:>9}: {len(df):>5} rows | {counts}")

# ──────────────────────────────────────────────────────────────
# CELL 3 — Tokenize
# ──────────────────────────────────────────────────────────────
MODEL_ID = "vinai/phobert-base-v2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

def make_ds(df):
    df = df.copy()
    df["label"] = df["label"].map(label2id)
    ds = Dataset.from_pandas(df[["message", "label"]].rename(columns={"message": "text"}))
    return ds.map(
        lambda x: tokenizer(x["text"], truncation=True, max_length=256),
        batched=True,
    )

train_ds = make_ds(train_df)
val_ds   = make_ds(val_df)
print(f"Tokenized — train: {len(train_ds)}, val: {len(val_ds)}")

# ──────────────────────────────────────────────────────────────
# CELL 4 — Model
# ──────────────────────────────────────────────────────────────
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID,
    num_labels=len(LABELS),
    label2id=label2id,
    id2label=id2label,
)
model.to(device)

# ──────────────────────────────────────────────────────────────
# CELL 5 — Train
# ──────────────────────────────────────────────────────────────
OUT_DIR = Path("/kaggle/working/phobert_fraud")

training_args = TrainingArguments(
    output_dir=str(OUT_DIR),
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    logging_steps=50,
    fp16=device == "cuda",
    push_to_hub=False,
    report_to="none",
    seed=SEED,
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy":     accuracy_score(labels, preds),
        "f1_macro":     f1_score(labels, preds, average="macro"),
        "f1_weighted":  f1_score(labels, preds, average="weighted"),
    }

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

print("Starting PhoBERT fine-tuning...")
trainer.train()

# ──────────────────────────────────────────────────────────────
# CELL 6 — Save best model
# ──────────────────────────────────────────────────────────────
BEST = OUT_DIR / "best"
trainer.save_model(str(BEST))
tokenizer.save_pretrained(str(BEST))
print(f"Best model saved: {BEST}")

# ──────────────────────────────────────────────────────────────
# CELL 7 — Evaluate both test sets
# ──────────────────────────────────────────────────────────────
def evaluate_set(name, df):
    df = df.copy()
    df["label_id"] = df["label"].map(label2id)
    ds = Dataset.from_pandas(df[["message", "label_id"]].rename(columns={"message": "text", "label_id": "label"}))
    ds = ds.map(lambda x: tokenizer(x["text"], truncation=True, max_length=256), batched=True)
    preds_out = trainer.predict(ds)
    preds = np.argmax(preds_out.predictions, axis=-1)
    y_true = df["label_id"].values

    acc  = accuracy_score(y_true, preds)
    f1m  = f1_score(y_true, preds, average="macro")
    f1w  = f1_score(y_true, preds, average="weighted")
    cm   = confusion_matrix(y_true, preds)
    report = classification_report(y_true, preds, target_names=LABELS, digits=4)

    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  Accuracy:       {acc:.4f}")
    print(f"  Macro-F1:       {f1m:.4f}")
    print(f"  Weighted-F1:    {f1w:.4f}")
    print(f"\nConfusion Matrix:")
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS).to_string())
    print(f"\nClassification Report:\n{report}")
    return {"name": name, "accuracy": float(acc), "f1_macro": float(f1m),
            "f1_weighted": float(f1w), "cm": cm.tolist()}

res_clean  = evaluate_set("Clean Test Set", test_df)
res_noisy  = evaluate_set("Adversarial Test Set", test_adv)

# ──────────────────────────────────────────────────────────────
# CELL 8 — Save comparison
# ──────────────────────────────────────────────────────────────
comp = pd.DataFrame([
    {"Test Set": res_clean["name"], "Accuracy": res_clean["accuracy"],
     "Macro-F1": res_clean["f1_macro"], "Weighted-F1": res_clean["f1_weighted"]},
    {"Test Set": res_noisy["name"], "Accuracy": res_noisy["accuracy"],
     "Macro-F1": res_noisy["f1_macro"], "Weighted-F1": res_noisy["f1_weighted"]},
])
print("\n" + comp.to_string(index=False))

results = {"clean": res_clean, "adversarial": res_noisy}
with open(OUT_DIR / "evaluation_results.json", "w") as f:
    json.dump(results, f, indent=2)
comp.to_csv(OUT_DIR / "comparison_results.csv", index=False)
print(f"\nSaved: {OUT_DIR}/comparison_results.csv")
print(f"Saved: {OUT_DIR}/evaluation_results.json")
