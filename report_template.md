# Báo cáo Đề tài 2 - ScamGuard AI

## Tóm tắt

Mục tiêu là xây dựng bộ phân loại tin nhắn tiếng Việt thành lừa đảo, quảng cáo rác và hợp lệ bằng hồi quy logistic, đồng thời đánh giá hiệu chuẩn xác suất.

## 1. Dữ liệu và đạo đức

- Nguồn, giấy phép và ngày thu thập: `[điền]`
- Số mẫu từng lớp: `[điền]`
- Quy trình ẩn danh: `[điền]`
- Tỷ lệ hai người gán nhãn độc lập: `[điền]`
- Cohen's kappa: `[điền]`

## 2. Phần A - Phương pháp

Trình bày log-likelihood Bernoulli/multinomial, gradient, Hessian, chính quy hóa L2, IRLS và mở rộng GLM. Mô tả TF-IDF word/character n-gram và các đặc trưng số URL, số điện thoại.

## 3. Phần B - Chứng minh

Trình bày sáu chứng minh theo `PROJECT_PLAN.md`, kèm giả thiết, ký hiệu và kết luận.

## 4. Phần C - Thực nghiệm

Chạy `python experiments.py` và `python evaluate.py`. Báo cáo accuracy, F1 macro, recall lớp lừa đảo, confusion matrix, ROC/PR và ECE.

## 5. Phần D - Ứng dụng

Mô tả giao diện Streamlit, API FastAPI, OCR, kiểm tra URL, ngưỡng cảnh báo theo chi phí và giới hạn sử dụng.

## 6. Hạn chế và hướng phát triển

Dữ liệu phải được mở rộng lên tối thiểu 3.000 mẫu có quyền sử dụng; cần kiểm thử theo thời gian và theo dõi trôi khái niệm trước khi triển khai thật.
