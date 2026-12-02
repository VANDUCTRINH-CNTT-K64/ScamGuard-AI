# ScamGuard AI - Đề tài 2

## Tên đề tài

Hồi quy logistic, mô hình tuyến tính tổng quát và hiệu chuẩn xác suất; ứng dụng phát hiện tin nhắn lừa đảo tiếng Việt.

## Phần A - Phát triển phương pháp và cài đặt

- Hồi quy logistic nhị phân và đa lớp với chính quy hóa L2.
- TF-IDF word n-gram và character n-gram cho văn bản tiếng Việt.
- So sánh Logistic Regression với Multinomial Naive Bayes và Linear SVM.
- Đánh giá hiệu chuẩn xác suất bằng ECE; có thể mở rộng Platt scaling/temperature scaling.
- API và giao diện Streamlit đã tích hợp mô hình logistic.

## Phần B - Chứng minh lý thuyết cần trình bày trong báo cáo

1. Gradient và Hessian của log-likelihood logistic.
2. Vai trò của chính quy hóa L2 khi dữ liệu phân tách hoàn hảo.
3. GLM với liên kết logit và trường hợp Bernoulli.
4. Log-loss, Brier score và quy tắc tính điểm thích hợp chặt.
5. Ngưỡng Bayes khi chi phí bỏ sót tin nhắn lừa đảo cao hơn báo động nhầm.
6. Hiệu chỉnh prior khi tỷ lệ lớp thay đổi giữa huấn luyện và triển khai.

## Phần C - Bài tập thực nghiệm

- Thí nghiệm logistic trên dữ liệu nhỏ có và không có chính quy hóa.
- Vẽ đường hội tụ theo số vòng lặp.
- So sánh ROC và precision-recall khi tỷ lệ tin lừa đảo thay đổi.
- Báo cáo F1 macro, recall lớp scam và ECE.

## Phần D - Ứng dụng thực tế

- Thu thập tối thiểu 3.000 tin nhắn thuộc ba lớp: lừa đảo, quảng cáo rác, hợp lệ.
- Ẩn danh số điện thoại, tài khoản, họ tên, mã giao dịch; không truy cập URL trong tin nhắn.
- Gán nhãn theo hướng dẫn, có ít nhất 20% dữ liệu được hai người gán nhãn độc lập và báo cáo Cohen's kappa.
- Chia tập theo thời gian để kiểm tra khả năng chống trôi khái niệm.
- Chọn ngưỡng theo ma trận chi phí, ưu tiên recall của lớp lừa đảo.

Các biểu mẫu và quy tắc thực hiện nằm trong `data/labeling_guide.md`, `data/collection_log_template.csv` và `data/cost_matrix.json`.

`data/messages.csv` trong bản demo hiện chỉ là dữ liệu minh họa. Khi làm báo cáo chính thức, thay bằng dữ liệu có nguồn, giấy phép và quy trình ẩn danh rõ ràng.
