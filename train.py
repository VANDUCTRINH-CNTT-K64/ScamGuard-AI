from pathlib import Path

from src.modeling import train_from_csv

BASE = Path(__file__).parent
data_path = BASE / "data" / "combined_external_dataset.csv"
if not data_path.exists():
    data_path = BASE / "data" / "labeled_dataset.csv"
if not data_path.exists():
    data_path = BASE / "data" / "messages.csv"
model = train_from_csv(data_path, BASE / "models" / "message_model.joblib")
print(f"Đã huấn luyện {len(model.classes_)} lớp: {', '.join(model.classes_)}")
