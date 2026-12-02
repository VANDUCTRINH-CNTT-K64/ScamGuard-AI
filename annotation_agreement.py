from pathlib import Path
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

path = Path(__file__).parent / "data" / "annotations.csv"
if not path.exists():
    raise SystemExit("Hãy sao chép annotations_template.csv thành data/annotations.csv và điền nhãn.")
data = pd.read_csv(path)
data["annotator_1"] = data["annotator_1"].fillna("").astype(str).str.strip()
data["annotator_2"] = data["annotator_2"].fillna("").astype(str).str.strip()
data = data[(data["annotator_1"] != "") & (data["annotator_2"] != "")]
if data.empty:
    raise SystemExit("Chưa có mẫu nào được cả hai người gán nhãn.")
allowed = {"normal", "scam", "advertising"}
for column in ("annotator_1", "annotator_2"):
    invalid = sorted(set(data[column]) - allowed)
    if invalid:
        raise SystemExit(f"Nhãn không hợp lệ trong {column}: {invalid}")
kappa = cohen_kappa_score(data["annotator_1"], data["annotator_2"], labels=sorted(allowed))
agreement = (data["annotator_1"] == data["annotator_2"]).mean()
print(f"Số mẫu gán nhãn đôi: {len(data)}")
print(f"Tỷ lệ đồng thuận thô: {agreement:.3f}")
print(f"Cohen's kappa: {kappa:.3f}")
print("Ma trận hàng=người 1, cột=người 2:")
print(confusion_matrix(data["annotator_1"], data["annotator_2"], labels=sorted(allowed)))
