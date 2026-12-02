from pathlib import Path
import pandas as pd

BASE = Path(__file__).parent
source = pd.read_csv(BASE / "data" / "annotations_final.csv")
data = source.rename(columns={"final_label": "label"})[["text", "label"]]
data = data[data["label"].isin(["normal", "scam", "advertising"])].drop_duplicates("text")
data.to_csv(BASE / "data" / "labeled_dataset.csv", index=False)
print(f"Đã tạo data/labeled_dataset.csv với {len(data)} mẫu")
print(data["label"].value_counts().to_string())
