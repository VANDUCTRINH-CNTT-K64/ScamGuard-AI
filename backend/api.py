from __future__ import annotations

from pathlib import Path
import sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.modeling import train_from_csv  # noqa: E402
from src.preprocessing import extract_urls, prepare_text  # noqa: E402
import joblib  # noqa: E402

MODEL_PATH = ROOT / "models" / "message_model.joblib"
DATA_PATH = ROOT / "data" / "messages.csv"
LABELS = {"normal": "Bình thường", "scam": "Có dấu hiệu lừa đảo", "advertising": "Quảng cáo"}

app = FastAPI(title="ScamGuard AI API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class MessageRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)


def get_model():
    if not MODEL_PATH.exists():
        return train_from_csv(DATA_PATH, MODEL_PATH)
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ScamGuard AI"}


@app.post("/predict")
def predict(request: MessageRequest) -> dict:
    model = get_model()
    clean = prepare_text(request.text)
    label = model.predict([clean])[0]
    probabilities = model.predict_proba([clean])[0]
    scores = dict(zip(model.classes_, probabilities))
    signals = []
    checks = [
        ("otp", "Tin nhắn nhắc đến mã OTP."),
        ("mật khẩu", "Tin nhắn nhắc đến mật khẩu."),
        ("chuyển khoản", "Có yêu cầu chuyển khoản."),
        ("trúng thưởng", "Có lời hứa về giải thưởng."),
    ]
    lowered = request.text.lower()
    for keyword, description in checks:
        if keyword in lowered:
            signals.append(description)
    return {
        "label": label,
        "label_name": LABELS.get(label, label),
        "confidence": round(float(scores[label]), 4),
        "probabilities": {key: round(float(value), 4) for key, value in scores.items()},
        "urls": extract_urls(request.text),
        "signals": signals,
    }
