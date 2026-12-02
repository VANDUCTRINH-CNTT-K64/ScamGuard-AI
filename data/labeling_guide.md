# Hướng dẫn thu thập, ẩn danh và gán nhãn

## Thu thập

Chỉ nhận tin nhắn từ bộ dữ liệu có giấy phép hoặc người gửi đã đồng ý. Ghi `source_id`, ngày thu thập, giấy phép, nguồn thật/tổng hợp và split dự kiến. Không mở URL trong tin nhắn.

## Ẩn danh bắt buộc

Thay số điện thoại, tài khoản ngân hàng, mã giao dịch, OTP, họ tên, địa chỉ và số giấy tờ bằng token như `[PHONE]`, `[BANK_ACC]`, `[OTP]`, `[PERSON]`, `[ACCOUNT]`. Một người rà soát thủ công mẫu ngẫu nhiên trước khi đưa vào kho huấn luyện.

## Nhãn

- `normal`: tin nhắn cá nhân hoặc thông báo dịch vụ hợp lệ, không dụ cung cấp bí mật/chuyển tiền bất thường.
- `scam`: mạo danh, lấy OTP/mật khẩu, ép chuyển tiền, phạt giả, trúng thưởng giả, vay nóng hoặc URL lừa đảo.
- `advertising`: quảng cáo tiếp thị không nhất thiết là lừa đảo; nếu có dấu hiệu chiếm đoạt thì ưu tiên `scam`.

Ít nhất 20% mẫu phải được hai người gán nhãn độc lập. Tính Cohen's kappa, thảo luận các mẫu bất đồng và lưu quyết định cuối cùng.
