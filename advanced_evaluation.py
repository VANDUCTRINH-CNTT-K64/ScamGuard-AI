"""ROC/PR, chia theo thời gian và hiệu chỉnh Platt scaling.

Nếu dữ liệu không có cột thời gian, script không tự tạo ngày giả; chỉ ghi rõ
không thể thực hiện đánh giá temporal split.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from src.modeling import build_model
from src.preprocessing import prepare_text

BASE = Path(__file__).parent
DATA = BASE / "data" / "combined_external_dataset.csv"
OUT = BASE / "reports"; OUT.mkdir(exist_ok=True)
df = pd.read_csv(DATA).dropna(subset=["text", "label"])
train, test = train_test_split(df, test_size=.25, random_state=42, stratify=df.label)
Xtr, Xte = train.text.map(prepare_text), test.text.map(prepare_text)
lb = LabelBinarizer().fit(df.label)
yte = lb.transform(test.label)
base = build_model(); base.fit(Xtr, train.label)
proba = base.predict_proba(Xte)
rows=[]
for i, label in enumerate(lb.classes_):
    rows.append({"class": label, "roc_auc": roc_auc_score(yte[:, i], proba[:, i]), "average_precision": average_precision_score(yte[:, i], proba[:, i])})
pd.DataFrame(rows).to_csv(OUT / "roc_pr_metrics.csv", index=False)

# Platt scaling: fit sigmoid calibrators on held-out calibration subset.
cal = CalibratedClassifierCV(build_model(), method="sigmoid", cv=3)
cal.fit(Xtr, train.label)
cal_proba = cal.predict_proba(Xte)
calibration = {"uncalibrated_log_loss": float(log_loss(test.label, proba, labels=base.classes_)), "platt_log_loss": float(log_loss(test.label, cal_proba, labels=cal.classes_)), "classes": list(cal.classes_)}
(OUT / "calibration_metrics.json").write_text(json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8")

time_cols = [c for c in df.columns if c.lower() in {"date", "datetime", "timestamp", "time", "created_at"}]
if time_cols:
    c=time_cols[0]; dates=pd.to_datetime(df[c], errors="coerce"); valid=df[dates.notna()].copy(); valid["_date"]=dates[dates.notna()]
    valid=valid.sort_values("_date"); cut=int(len(valid)*.75); tr, te=valid.iloc[:cut], valid.iloc[cut:]
    tm=build_model(); tm.fit(tr.text.map(prepare_text), tr.label); tp=tm.predict(te.text.map(prepare_text))
    (OUT/"temporal_split_metrics.json").write_text(json.dumps({"date_column":c,"n_train":len(tr),"n_test":len(te),"accuracy":float((tp==te.label).mean())}, ensure_ascii=False, indent=2), encoding="utf-8")
else:
    (OUT/"temporal_split_metrics.json").write_text(json.dumps({"status":"not_available","reason":"Dữ liệu hiện chỉ có text và label, không có cột thời gian."}, ensure_ascii=False, indent=2), encoding="utf-8")
print("Đã lưu ROC/PR, Platt scaling và trạng thái temporal split trong reports/")
