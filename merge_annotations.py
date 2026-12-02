from pathlib import Path
import pandas as pd
from sklearn.metrics import cohen_kappa_score

BASE = Path(__file__).parent
a = pd.read_csv(BASE / "data" / "annotations_annotator_1.csv")
b = pd.read_csv(BASE / "data" / "annotations_annotator_2.csv", usecols=["message_id", "label"])
b = b.rename(columns={"label": "annotator_2"})
a = a.rename(columns={"label": "annotator_1"})
merged = a[["message_id", "text", "annotator_1"]].merge(b, on="message_id", how="inner")
merged["agreement"] = merged["annotator_1"] == merged["annotator_2"]
merged["final_label"] = merged["annotator_1"].where(merged["agreement"], "")
merged["resolution_note"] = merged["agreement"].map({True: "Hai bộ nhãn trùng nhau", False: "Cần người quyết định cuối cùng"})
merged.to_csv(BASE / "data" / "annotations_merged.csv", index=False)
merged.loc[~merged["agreement"]].to_csv(BASE / "data" / "disagreements_to_review.csv", index=False)
kappa = cohen_kappa_score(merged["annotator_1"], merged["annotator_2"], labels=["normal", "scam", "advertising"])
print(f"Số mẫu đối chiếu: {len(merged)}")
print(f"Đồng thuận: {merged['agreement'].mean():.3f}")
print(f"Cohen's kappa: {kappa:.3f}")
print(f"Cần quyết định lại: {(~merged['agreement']).sum()}")
