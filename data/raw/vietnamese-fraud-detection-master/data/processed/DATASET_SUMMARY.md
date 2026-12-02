# Vietnamese Fraud Detection Dataset Summary

## Split Sizes & Class Distribution

| Label | Description | Train | Val | Test | Total |
|---|---|---|---|---|---|
| `legitimate` | Thông báo ngân hàng/dịch vụ hợp lệ | 1,275 | 225 | 439 | 1,939 |
| `phishing` | Giả mạo ngân hàng/thương hiệu, lấy OTP | 684 | 121 | 69 | 874 |
| `scam_loan` | Đòi nợ, vay nóng, phạt nguội, app lừa | 521 | 92 | 28 | 641 |
| `promotion` | Quảng cáo, game bài, cờ bạc, lừa nạp | 510 | 90 | 61 | 661 |
| **Total** | | **2,990** | **528** | **597** | **4,115** |

## Sources
1. Primary: `trannguyenthaituan/vietnamese_sms_dataset` (IEEE Access 2026, CC BY 4.0, real anonymized SMS).
2. Synthetic Augmentation: Realistic templates based on anti-phishing guidelines (Chống Lừa Đảo, BKAV, Bộ Thông tin & Truyền thông).

## Schema
- `message`: Text content with PII masked (`[PHONE]`, `[BANK]`, `[MONEY]`, `[DATE]`, `[ACCOUNT]`).
- `label`: Multi-class string (`legitimate`, `phishing`, `scam_loan`, `promotion`).
- `original_label`: 0 (ham) or 1 (spam) from original dataset.
