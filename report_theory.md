# Phần B - Chứng minh lý thuyết cho Đề tài 2

## B.1. Gradient và Hessian của hồi quy logistic

Với mẫu `x_i`, nhãn `y_i` và `p_i = sigma(x_i^T w)`, log-likelihood là

`ell(w) = sum_i [y_i log(p_i) + (1-y_i) log(1-p_i)]`.

Do `sigma'(z) = sigma(z)(1-sigma(z))`, ta có

`grad ell(w) = X^T(y-p)` và `Hess ell(w) = -X^T S X`, trong đó `S = diag(p_i(1-p_i))`. Vì `S` nửa xác định dương, Hessian của log-likelihood nửa xác định âm, nên log-likelihood là hàm lõm.

## B.2. Chính quy hóa L2

Tối ưu hóa âm log-likelihood có chính quy hóa:

`J(w) = -ell(w) + (lambda/2)||w||_2^2`.

Gradient là `X^T(p-y) + lambda w`; Hessian là `X^T S X + lambda I`. Với `lambda > 0`, Hessian xác định dương trên mọi hướng, nên bài toán có nghiệm duy nhất trong điều kiện thông thường. Chính quy hóa làm giảm độ lớn hệ số và giảm nguy cơ quá khớp.

## B.3. GLM và liên kết logit

GLM giả định `g(mu_i) = x_i^T w`. Với phân phối Bernoulli, `mu_i = P(Y_i=1|x_i)` và liên kết chính tắc là `g(mu)=log(mu/(1-mu))`. Suy ra `mu_i = sigma(x_i^T w)`, chính là hồi quy logistic. IRLS cập nhật nghiệm bằng hệ phương trình Newton với trọng số `p_i(1-p_i)`.

## B.4. Log-loss và Brier score

Log-loss nhị phân là `-y log(q) - (1-y) log(1-q)`. Kỳ vọng theo `Y~Bernoulli(p)` đạt cực tiểu tại `q=p`, vì đạo hàm theo q là `-p/q + (1-p)/(1-q)` và bằng 0 khi `q=p`; đạo hàm bậc hai dương. Brier score `(q-y)^2` cũng có kỳ vọng `p(1-q)^2+(1-p)q^2`, đạt cực tiểu tại `q=p`. Vì vậy cả hai là proper scoring rules.

## B.5. Ngưỡng Bayes theo chi phí

Gọi `C_FN` là chi phí bỏ sót scam và `C_FP` là chi phí báo động nhầm. Khi xác suất scam là `p`, dự đoán scam có chi phí kỳ vọng `(1-p)C_FP`; dự đoán normal có chi phí `p C_FN`. Chọn scam khi `(1-p)C_FP <= p C_FN`, tương đương `p >= C_FP/(C_FN+C_FP)`. Khi `C_FN` lớn, ngưỡng giảm để tăng recall lớp scam.

## B.6. Hiệu chuẩn và ECE

Một mô hình được hiệu chuẩn nếu trong các nhóm dự đoán độ tin cậy q, tỷ lệ đúng gần q. ECE chia độ tin cậy thành M khoảng và tính `sum_m |B_m|/n * |accuracy(B_m)-confidence(B_m)|`. ECE càng thấp càng tốt. Khi triển khai, Platt scaling hoặc temperature scaling có thể được học trên validation set, không được học trên test set.
