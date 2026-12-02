from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import streamlit as st
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.preprocessing import extract_urls, prepare_text
from src.modeling import train_from_csv
from src.url_detection import inspect_urls


BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "combined_external_dataset.csv"
if not DATA_PATH.exists():
    DATA_PATH = BASE_DIR / "data" / "labeled_dataset.csv"
if not DATA_PATH.exists():
    DATA_PATH = BASE_DIR / "data" / "messages.csv"
MODEL_PATH = BASE_DIR / "models" / "message_model.joblib"
LABELS = {"normal": "Bình thường", "scam": "Có dấu hiệu lừa đảo", "advertising": "Quảng cáo"}
URL_RE = re.compile(r"https?://[^\s]+|www\.[^\s]+", re.IGNORECASE)


@st.cache_resource
def load_model() -> Pipeline:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_mtime >= DATA_PATH.stat().st_mtime:
        return joblib.load(MODEL_PATH)
    data = pd.read_csv(DATA_PATH).dropna(subset=["text", "label"])
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), strip_accents=None, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1, sublinear_tf=True)),
    ])
    model = Pipeline([("features", features), ("classifier", LogisticRegression(max_iter=1200, class_weight="balanced"))])
    model.fit(data["text"].map(prepare_text), data["label"].astype(str))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model


def find_signals(message: str) -> list[str]:
    signals = []
    checks = [
        (r"\botp\b|mã xác minh|mã xác thực", "Tin nhắn nhắc đến mã OTP/mã xác minh."),
        (r"mật khẩu|password|thông tin đăng nhập", "Tin nhắn yêu cầu hoặc nhắc đến thông tin đăng nhập."),
        (r"chuyển (khoản|tiền)|đóng phí|nộp phạt|phí nhận", "Có yêu cầu chuyển tiền, đóng phí hoặc nộp phạt."),
        (r"trúng thưởng|nhận quà|hỗ trợ tiền|hoàn tiền", "Có lời hứa về giải thưởng, quà tặng hoặc tiền hỗ trợ."),
        (r"khóa|khoá|đình chỉ|khẩn cấp|ngay lập tức|xác minh", "Tạo cảm giác khẩn cấp hoặc đe dọa khóa tài khoản."),
        (r"căn cước|cccd|số cmnd", "Nhắc đến giấy tờ định danh cá nhân."),
    ]
    for pattern, description in checks:
        if re.search(pattern, message, re.IGNORECASE):
            signals.append(description)
    urls = extract_urls(message)
    if urls:
        signals.append(f"Có {len(urls)} đường dẫn; hãy tự kiểm tra tên miền trước khi mở.")
    return signals


st.set_page_config(page_title="ScamGuard AI", page_icon="🛡️", layout="centered")
st.title("🛡️ ScamGuard AI")
st.caption("Bản thử nghiệm phát hiện tin nhắn đáng ngờ bằng học máy")
st.info("Đây là công cụ tham khảo. Kết quả có thể sai; không gửi OTP, mật khẩu hoặc chuyển tiền chỉ dựa trên tin nhắn.")

if "history" not in st.session_state:
    st.session_state.history = []
if "feedback" not in st.session_state:
    st.session_state.feedback = []

ocr_to_check = st.session_state.pop("ocr_to_check", "")
message = st.text_area("Dán nội dung tin nhắn cần kiểm tra", value=ocr_to_check, height=180, placeholder="Ví dụ: Tài khoản của bạn bị khóa, bấm link để xác minh...")

with st.expander("Hoặc tải ảnh chụp tin nhắn (OCR)"):
    image_file = st.file_uploader("Chọn ảnh PNG/JPG", type=["png", "jpg", "jpeg"], key="ocr_image")
    if image_file is not None:
        st.image(image_file, caption="Ảnh đã chọn", use_container_width=True)
        if st.button("Trích xuất chữ từ ảnh", key="run_ocr"):
            try:
                import pytesseract
                from PIL import Image
                try:
                    extracted = pytesseract.image_to_string(Image.open(image_file), lang="vie+eng")
                except Exception:
                    extracted = pytesseract.image_to_string(Image.open(image_file), lang="eng")
                if extracted.strip():
                    st.session_state.ocr_text = extracted.strip()
                    st.success("Đã trích xuất chữ. Hãy kiểm tra lại nội dung trước khi phân tích.")
                else:
                    st.warning("Không đọc được chữ trong ảnh.")
            except ImportError:
                st.error("Chưa có thư viện OCR. Hãy chạy: pip install pillow pytesseract")
            except Exception as exc:
                st.error(f"OCR chưa sẵn sàng trên máy này: {exc}")
    if st.session_state.get("ocr_text"):
        st.text_area("Nội dung OCR", value=st.session_state.ocr_text, height=120, key="ocr_preview")
        if st.button("Dùng nội dung OCR để kiểm tra", key="use_ocr"):
            st.session_state["ocr_to_check"] = st.session_state.ocr_text
            st.rerun()

if st.button("Kiểm tra tin nhắn", type="primary", use_container_width=True):
    if not message.strip():
        st.warning("Bạn hãy nhập nội dung tin nhắn trước.")
    else:
        model = load_model()
        prediction = model.predict([prepare_text(message)])[0]
        probabilities = model.predict_proba([prepare_text(message)])[0]
        probability = dict(zip(model.classes_, probabilities))
        title = LABELS.get(prediction, prediction)
        if prediction == "scam":
            st.error(f"Kết quả: {title}")
        elif prediction == "advertising":
            st.warning(f"Kết quả: {title}")
        else:
            st.success(f"Kết quả: {title}")
        st.metric("Mức tin cậy của dự đoán", f"{probability[prediction] * 100:.1f}%")
        st.caption("Đây là xác suất do mô hình ước lượng trên bộ dữ liệu mẫu nhỏ, không phải xác suất tin nhắn thực sự an toàn.")

        signals = find_signals(message)
        scam_probability = probability.get("scam", 0.0)
        risk_score = min(1.0, scam_probability + min(0.25, len(signals) * 0.04))
        st.subheader("Mức rủi ro tổng hợp")
        st.progress(risk_score, text=f"{risk_score * 100:.0f}% — {'Cao' if risk_score >= 0.65 else 'Trung bình' if risk_score >= 0.35 else 'Thấp'}")
        urls = extract_urls(message)
        if urls:
            st.caption("URL được trích xuất: " + ", ".join(urls))
            url_findings = inspect_urls(urls)
            if url_findings:
                st.warning("Phân tích URL")
                for finding in url_findings:
                    st.write(f"• {finding}")
        st.subheader("Dấu hiệu được nhận thấy")
        if signals:
            for signal in signals:
                st.write(f"• {signal}")
        else:
            st.write("Chưa phát hiện dấu hiệu theo các quy tắc cơ bản.")

        st.subheader("Khuyến cáo")
        st.write("Không mở liên kết lạ, không cung cấp OTP/mật khẩu và không chuyển phí để nhận thưởng. Hãy liên hệ tổ chức qua ứng dụng hoặc số điện thoại chính thức.")
        st.session_state.history.insert(0, {"Tin nhắn": message, "Kết quả": title, "Độ tin cậy": f"{probability[prediction] * 100:.1f}%"})
        st.write("Kết quả này có hữu ích không?")
        feedback_cols = st.columns(2)
        if feedback_cols[0].button("✅ Đúng", key="feedback_yes"):
            st.session_state.feedback.append("đúng")
            st.toast("Đã ghi nhận phản hồi.")
        if feedback_cols[1].button("❌ Chưa đúng", key="feedback_no"):
            st.session_state.feedback.append("chưa đúng")
            st.toast("Đã ghi nhận phản hồi để cải thiện dữ liệu.")

st.divider()
st.subheader("Kiểm tra hàng loạt")
uploaded = st.file_uploader("Tải CSV có cột text", type=["csv"])
if uploaded is not None:
    batch = pd.read_csv(uploaded)
    if "text" not in batch.columns:
        st.error("CSV cần có cột `text`.")
    else:
        batch_model = load_model()
        batch["prediction"] = batch_model.predict(batch["text"].fillna("").map(prepare_text))
        batch["prediction"] = batch["prediction"].map(LABELS).fillna(batch["prediction"])
        st.dataframe(batch, use_container_width=True)
        st.download_button("Tải kết quả CSV", batch.to_csv(index=False).encode("utf-8-sig"), "scamguard-results.csv", "text/csv")

if st.session_state.history:
    with st.expander("Lịch sử kiểm tra trong phiên này"):
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        st.download_button("Tải lịch sử CSV", history_df.to_csv(index=False).encode("utf-8-sig"), "scamguard-history.csv", "text/csv")

with st.expander("Thông tin về phiên bản này"):
    st.write("Mô hình Logistic Regression dùng TF-IDF từ và ký tự, được huấn luyện từ các ví dụ minh họa trong data/messages.csv. Bộ dữ liệu hiện rất nhỏ và chưa đại diện cho tin nhắn thực tế; cần thay bằng dữ liệu có nguồn và giấy phép rõ ràng trước khi đánh giá hoặc sử dụng thật.")
    data_info = pd.read_csv(DATA_PATH)
    st.write(f"Bộ dữ liệu hiện tại: {len(data_info)} mẫu — " + ", ".join(f"{label}: {(data_info['label'] == label).sum()}" for label in sorted(data_info['label'].unique())))
    if st.session_state.feedback:
        st.write(f"Phản hồi trong phiên: {len(st.session_state.feedback)} lượt.")
