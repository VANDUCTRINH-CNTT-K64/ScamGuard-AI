from pathlib import Path

import json
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.modeling import build_model
from src.preprocessing import prepare_text
from src.evaluation import expected_calibration_error, scam_metrics

BASE = Path(__file__).parent
data_path = BASE / "data" / "combined_external_dataset.csv"
if not data_path.exists():
    data_path = BASE / "data" / "labeled_dataset.csv"
if not data_path.exists():
    data_path = BASE / "data" / "messages.csv"
data = pd.read_csv(data_path).dropna(subset=["text", "label"])
train, test = train_test_split(data, test_size=0.25, random_state=42, stratify=data["label"])
model = build_model()
model.fit(train["text"].map(prepare_text), train["label"])
pred = model.predict(test["text"].map(prepare_text))
probabilities = model.predict_proba(test["text"].map(prepare_text))
print(classification_report(test["label"], pred, zero_division=0))
print("Metrics:", scam_metrics(test["label"], pred))
encoded_labels = [list(model.classes_).index(value) for value in test["label"]]
print("ECE:", round(expected_calibration_error(encoded_labels, probabilities), 4))
print("Confusion matrix (rows=thực tế, cột=dự đoán):")
print(confusion_matrix(test["label"], pred, labels=sorted(data["label"].unique())))

# Lưu kết quả để đưa thẳng vào báo cáo/slide.
(BASE / "reports").mkdir(exist_ok=True)
labels = sorted(data["label"].unique())
cm = confusion_matrix(test["label"], pred, labels=labels)
metrics = scam_metrics(test["label"], pred)
metrics.update({
    "dataset": data_path.name,
    "n_total": int(len(data)),
    "n_test": int(len(test)),
    "labels": labels,
    "ece": float(expected_calibration_error(encoded_labels, probabilities)),
})
(BASE / "reports" / "evaluation_metrics.json").write_text(
    json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
)
pd.DataFrame(cm, index=labels, columns=labels).to_csv(
    BASE / "reports" / "confusion_matrix.csv", encoding="utf-8-sig"
)
print("Đã lưu reports/evaluation_metrics.json và reports/confusion_matrix.csv")
