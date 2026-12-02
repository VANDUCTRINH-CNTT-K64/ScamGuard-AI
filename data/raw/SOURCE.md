# Nguồn dữ liệu đã tải

- Tệp: `vietnamese_sms_full_dataset.csv`
- Nguồn: https://github.com/trannguyenthaituan251209/vietnamese_sms_dataset
- Giấy phép: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Quy mô công bố: 2.991 mẫu, nhãn nhị phân (0 hợp lệ, 1 rác/lừa đảo)
- Trạng thái: dữ liệu đã ẩn danh theo mô tả của tác giả; cần kiểm tra lại trước khi đưa vào báo cáo.

Bộ này chưa có lớp quảng cáo riêng, nên không tự động gán nhãn quảng cáo. Script `prepare_dataset.py` giữ nguyên dữ liệu gốc và ghép các mẫu quảng cáo minh họa để chạy thử ba lớp.

## Nguồn bổ sung

- Repository: https://github.com/tocong282/vietnamese-fraud-detection
- Quy mô được mô tả: 4.115 mẫu, bốn nhãn, gồm dữ liệu gốc và phần tăng cường tổng hợp.
- Quy đổi nhãn: `legitimate` -> `normal`; `phishing` và `scam_loan` -> `scam`; `promotion` -> `advertising`.
- Giấy phép toàn bộ repository chưa được xác minh đầy đủ; chỉ dùng cho thử nghiệm nội bộ cho đến khi kiểm tra điều khoản.
