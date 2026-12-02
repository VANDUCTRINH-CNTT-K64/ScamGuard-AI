from pathlib import Path
import pandas as pd

BASE = Path(__file__).parent
raw = pd.read_csv(BASE / "data" / "raw" / "vietnamese_sms_full_dataset.csv")
prepared = pd.DataFrame({"text": raw["message"].fillna(""), "label": raw["label"].map({0: "normal", 1: "scam"})})
demo = pd.read_csv(BASE / "data" / "messages.csv")
advertising = demo[demo["label"] == "advertising"]
prepared = pd.concat([prepared, advertising], ignore_index=True).drop_duplicates("text")
prepared.to_csv(BASE / "data" / "processed_messages.csv", index=False)
print(f"Đã tạo {len(prepared)} mẫu tại data/processed_messages.csv")
print(prepared["label"].value_counts().to_string())
