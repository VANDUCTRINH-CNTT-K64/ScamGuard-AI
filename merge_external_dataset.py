from pathlib import Path
import pandas as pd

BASE = Path(__file__).parent
external = BASE / "data" / "raw" / "vietnamese-fraud-detection-master" / "data" / "processed"
frames = []
for name in ("train.csv", "val_split.csv", "test.csv"):
    path = external / name
    if path.exists():
        frames.append(pd.read_csv(path, usecols=["message", "label"]))
if not frames:
    raise SystemExit("Không tìm thấy các tệp train/val/test của bộ dữ liệu bổ sung.")
data = pd.concat(frames, ignore_index=True).rename(columns={"message": "text"})
data["label"] = data["label"].map({"legitimate": "normal", "phishing": "scam", "scam_loan": "scam", "promotion": "advertising"})
data = data.dropna(subset=["text", "label"]).drop_duplicates("text")
data.to_csv(BASE / "data" / "combined_external_dataset.csv", index=False)
print(f"Đã ghép {len(data)} mẫu duy nhất vào data/combined_external_dataset.csv")
print(data["label"].value_counts().to_string())
