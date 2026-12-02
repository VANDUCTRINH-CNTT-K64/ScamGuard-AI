# BÁO CÁO ĐỀ TÀI 2

## Hồi quy logistic và mô hình tuyến tính tổng quát trong phát hiện tin nhắn lừa đảo tiếng Việt

**Sinh viên:** …  **Lớp:** …  **Giảng viên:** …  **Năm học:** 2026

## Tóm tắt

ScamGuard AI phân loại tin nhắn tiếng Việt thành `normal`, `scam` và `advertising` bằng hồi quy logistic đa lớp. Hệ thống dùng TF-IDF word n-gram và character n-gram, cung cấp xác suất để đánh giá hiệu chuẩn và điều chỉnh ngưỡng theo chi phí. Tập dữ liệu kết hợp có 3.215 mẫu duy nhất. Logistic Regression đạt accuracy 0.960199, F1-macro 0.952292 và recall scam 0.967427 trên phép chia thực nghiệm cố định.

## 1. Đặt vấn đề và mục tiêu

Tin nhắn lừa đảo thường chứa yêu cầu khẩn cấp, liên kết đáng ngờ, OTP hoặc chuyển tiền. Mục tiêu là xây dựng bộ phân loại có thể tái lập, có giải thích lý thuyết, so sánh mô hình và tích hợp thành ứng dụng cảnh báo an toàn. Đề tài tập trung vào hồi quy logistic, GLM, hiệu chuẩn xác suất và quyết định ngưỡng theo chi phí.

## 2. Dữ liệu, nguồn và đạo đức

`data/combined_external_dataset.csv` gồm 3.215 mẫu duy nhất: normal 1.479, scam 1.226, advertising 510. Tập 644 mẫu là tập con 20% cho quy trình gán nhãn đôi. Nguồn và giấy phép ghi tại `data/raw/SOURCE.md`: Vietnamese SMS Dataset có CC BY 4.0; Vietnamese Fraud Detection chỉ dùng thử nghiệm nội bộ vì chưa xác minh đầy đủ giấy phép. Một phần dữ liệu là tăng cường/tổng hợp và phải ghi rõ khi công bố.

Pipeline chuẩn hóa Unicode, viết thường, ẩn danh số điện thoại/tài khoản/mã nhạy cảm và không truy cập URL. Ứng dụng không yêu cầu OTP, mật khẩu hoặc thông tin chuyển tiền.

Kết quả hiện có agreement 0.430, kappa 0.086 trên 644 mẫu và 367 bất đồng. Đây là kết quả tự động từ nhãn tham chiếu và heuristic, **không phải** bằng chứng hai người thật sự gán nhãn độc lập. Báo cáo chính thức cần hai người đọc độc lập rồi chạy lại `annotation_agreement.py`.

## 3. Cơ sở lý thuyết

Với `pᵢ=σ(xᵢᵀw)`, `σ(z)=1/(1+e⁻ᶻ)`, log-likelihood là `ℓ=Σ[yᵢlog pᵢ+(1-yᵢ)log(1-pᵢ)]`. Gradient `∇ℓ=Xᵀ(y-p)` và Hessian `∇²ℓ=-XᵀSX`, với `S=diag(pᵢ(1-pᵢ))`; do S nửa xác định dương, log-likelihood lõm.

Chính quy hóa L2 dùng `J=-ℓ+(λ/2)||w||²`, gradient `Xᵀ(p-y)+λw`, Hessian `XᵀSX+λI`. Với `λ>0`, nghiệm ổn định hơn khi dữ liệu phân tách.

GLM Bernoulli với liên kết logit `log(μ/(1-μ))=xᵀw` suy ra `μ=σ(xᵀw)`, tức hồi quy logistic. Log-loss và Brier score đạt kỳ vọng nhỏ nhất tại xác suất thật `q=p`, nên là proper scoring rules. Nếu `C_FN` là chi phí bỏ sót và `C_FP` là báo động nhầm, ngưỡng Bayes là `t=C_FP/(C_FN+C_FP)`. Khi prior lớp thay đổi, điều chỉnh posterior theo `p_new(y|x) ∝ p_train(y|x)π_new(y)/π_train(y)`. ECE đo sai lệch giữa confidence và accuracy theo các bin.

## 4. Phương pháp

Văn bản được chuẩn hóa và biểu diễn bằng TF-IDF word n-gram `(1,2)` kết hợp character n-gram `(2,5)`. Mô hình chính là Logistic Regression L2 với `class_weight="balanced"`; mô hình đối chứng là Multinomial Naive Bayes và Linear SVM. Dữ liệu chia train/test 75/25, phân tầng, `random_state=42`.

## 5. Thực nghiệm và kết quả

Chạy `python train.py`, `python evaluate.py`, `python experiments.py`. Kết quả lưu tại `reports/model_comparison.csv`, `reports/evaluation_metrics.json`, `reports/confusion_matrix.csv`.

| Mô hình | Accuracy | F1 macro | Recall scam |
|---|---:|---:|---:|
| Logistic Regression | 0.960199 | 0.952292 | 0.967427 |
| Linear SVM | 0.960199 | 0.950441 | 0.977199 |
| Naive Bayes | 0.910448 | 0.881437 | 0.925801 |

Logistic Regression được chọn vì đạt F1 macro cao và cung cấp xác suất. Linear SVM có recall scam cao hơn trong phép chia này nhưng cần bước hiệu chuẩn riêng nếu muốn dùng xác suất.

## 6. Thiết kế hệ thống

Streamlit cung cấp giao diện nhập tin nhắn và hiển thị nhãn, xác suất, cảnh báo. FastAPI cung cấp API dự đoán cho frontend HTML. Thành phần URL phát hiện liên kết rủi ro; OCR hỗ trợ ảnh chụp khi được cấu hình. Mô hình lưu tại `models/message_model.joblib`.

## 7. Quyết định chi phí và triển khai

Ma trận chi phí nằm ở `data/cost_matrix.json`. Không dùng ngưỡng 0.5 máy móc. Nếu bỏ sót scam đắt hơn báo động nhầm, giảm ngưỡng để tăng recall; chọn ngưỡng trên validation và báo cáo precision–recall.

## 8. Hạn chế

Dữ liệu nhiều nguồn, có phần tổng hợp và nhãn có thể lệch. Chia ngẫu nhiên chưa đo drift theo thời gian. Kappa hiện tại chưa đại diện cho hai người thật. Mô hình chỉ là công cụ tham khảo, không tự động khóa tài khoản hay kết luận pháp lý.

## 9. Kết luận và hướng phát triển

Đề tài đã hoàn thành pipeline GLM logistic, tiền xử lý văn bản, so sánh mô hình, đánh giá xác suất và ứng dụng. Bước tiếp theo là gán nhãn người thật, tách test theo thời gian, hiệu chuẩn trên validation, kiểm thử dữ liệu mới và theo dõi drift.

## Tài liệu tham khảo

1. `data/raw/SOURCE.md` và các repository nguồn được liệt kê trong đó.
2. Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning*.
3. Murphy, *Probabilistic Machine Learning: An Introduction*.
4. `PROJECT_PLAN.md`, mã nguồn và kết quả trong `reports/`.
