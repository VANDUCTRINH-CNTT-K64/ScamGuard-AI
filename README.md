# ScamGuard AI (bản khởi đầu)

Ứng dụng Streamlit phân loại tin nhắn tiếng Việt thành **bình thường**, **lừa đảo** hoặc **quảng cáo**. Mô hình Logistic Regression dùng TF-IDF word n-gram và character n-gram, có tiền xử lý Unicode, ẩn danh số điện thoại và phân tích dấu hiệu đáng ngờ.

Đây là bản triển khai cho **Đề tài 2 - Hồi quy logistic, mô hình tuyến tính tổng quát và hiệu chuẩn xác suất**. Xem [PROJECT_PLAN.md](PROJECT_PLAN.md) để đối chiếu yêu cầu Phần A, B, C và D của đề cương.

## Chạy trên Windows

1. Cài Python 3.10 trở lên.
2. Mở thư mục này trong VS Code.
3. Mở Terminal trong VS Code và chạy:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Hoặc trên PowerShell, dùng script đã tắt lời nhắc email của Streamlit:

```powershell
.\run.ps1
```

Huấn luyện/lưu mô hình riêng và đánh giá:

```powershell
python train.py
python evaluate.py
python experiments.py
python validate_dataset.py
python prepare_dataset.py
python merge_external_dataset.py
python annotation_agreement.py
python merge_annotations.py
```

Chạy backend API:

```powershell
uvicorn backend.api:app --reload --port 8000
```

Nếu gặp `ModuleNotFoundError: No module named 'fastapi'`, hãy cài dependencies trong đúng môi trường đang chạy:

```powershell
python -m pip install -r requirements.txt
```

Nếu đã tạo môi trường ảo, hãy kích hoạt trước:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Sau đó mở tài liệu API tại `http://127.0.0.1:8000/docs`.

Mở frontend tĩnh (sau khi backend đang chạy):

```powershell
cd frontend
python -m http.server 3000
```

Mở `http://127.0.0.1:3000`.

Nếu PowerShell chặn kích hoạt môi trường, có thể gọi trực tiếp `\.venv\Scripts\python.exe -m pip install -r requirements.txt`, sau đó `\.venv\Scripts\python.exe -m streamlit run app.py`.

## Dữ liệu

`data/messages.csv` chỉ chứa ví dụ minh họa để trình diễn luồng ứng dụng. Không xem các ví dụ hoặc điểm tin cậy là kết quả thực nghiệm. Trước khi báo cáo mô hình, hãy thu thập dữ liệu có quyền sử dụng, ghi nguồn/giấy phép, gán nhãn nhất quán, loại trùng lặp và đánh giá trên tập kiểm thử tách biệt. Thư mục `models/` được tạo khi chạy `train.py` hoặc lần đầu mở ứng dụng.

## Cấu trúc

```text
app.py
data/messages.csv
src/preprocessing.py
src/modeling.py
src/url_detection.py
src/irls.py
backend/api.py
frontend/index.html
experiments.py
validate_dataset.py
report_template.md
report_theory.md
slides_outline.md
data/labeling_guide.md
data/collection_log_template.csv
data/cost_matrix.json
src/cost_sensitive.py
train.py
evaluate.py
requirements.txt
README.md
```
