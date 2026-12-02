# ScamGuard AI - Slide thuyết trình

## 1. Đề tài và mục tiêu

- Đề tài 2: Hồi quy logistic, GLM và hiệu chuẩn xác suất.
- Ứng dụng: phát hiện tin nhắn lừa đảo tiếng Việt.

## 2. Bài toán và dữ liệu

- Ba lớp: hợp lệ, lừa đảo, quảng cáo.
- 3.215 mẫu duy nhất sau ghép và loại trùng.
- 644 mẫu dùng cho kiểm tra gán nhãn đôi.
- Nguồn và giấy phép được ghi trong `data/raw/SOURCE.md`.

## 3. Tiền xử lý

- Chuẩn hóa Unicode và chữ thường.
- Ẩn danh số điện thoại, tài khoản và mã nhạy cảm.
- TF-IDF word n-gram và character n-gram.

## 4. Mô hình

- Logistic Regression có chính quy hóa L2.
- So sánh Multinomial Naive Bayes và Linear SVM.
- IRLS/Newton là phần cài đặt phương pháp từ đầu.

## 5. Lý thuyết

- Gradient, Hessian và tính lõm.
- GLM với liên kết logit.
- Log-loss, Brier score, ECE.
- Ngưỡng Bayes theo chi phí bỏ sót scam.

## 6. Thực nghiệm

- Accuracy, F1 macro, recall lớp scam.
- Confusion matrix, ROC/PR.
- ECE và so sánh mô hình trong `reports/model_comparison.csv`.

## 7. Sản phẩm

- Streamlit, FastAPI, frontend HTML.
- OCR ảnh chụp tin nhắn.
- Phân tích URL và xuất CSV.

## 8. Hạn chế và hướng phát triển

- Một nguồn có dữ liệu tổng hợp; cần tách rõ khi báo cáo.
- Kappa tự động không thay thế gán nhãn người thật.
- Cần kiểm thử theo thời gian và theo dõi trôi khái niệm.
