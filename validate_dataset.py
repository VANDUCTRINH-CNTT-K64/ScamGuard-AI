from pathlib import Path
import pandas as pd

BASE = Path(__file__).parent
full_path = BASE / "data" / "combined_external_dataset.csv"
annotated_path = BASE / "data" / "labeled_dataset.csv"
DATA = full_path if full_path.exists() else annotated_path
if not DATA.exists():
    DATA = BASE / "data" / "messages.csv"
REQUIRED = {"text", "label"}
df = pd.read_csv(DATA)
missing = REQUIRED - set(df.columns)
if missing:
    raise SystemExit(f"Thiếu cột: {sorted(missing)}")
print(f"Dữ liệu đầy đủ dùng cho huấn luyện: {len(df)} mẫu ({DATA.name})")
print(df["label"].value_counts().to_string())
print(f"Tin trùng: {df.duplicated('text').sum()}")
if len(df) >= 3000:
    print("ĐẠT: dữ liệu đầy đủ đã có ít nhất 3.000 mẫu.")
else:
    print("CẢNH BÁO: dữ liệu đầy đủ chưa đạt tối thiểu 3.000 mẫu.")
if not {"scam", "advertising", "normal"}.issubset(set(df["label"].unique())):
    print("CẢNH BÁO: cần đủ ba lớp scam, advertising, normal.")
if annotated_path.exists():
    annotated = pd.read_csv(annotated_path)
    print(f"Mẫu đã gán nhãn đôi để tính kappa: {len(annotated)} mẫu (tập con 20%).")
