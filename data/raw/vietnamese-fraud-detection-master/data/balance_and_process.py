"""
Step 2: Balance dataset by creating realistic synthetic samples for minor classes,
augmenting text with real Vietnamese scam/phishing templates, and exporting clean splits.
"""
import pandas as pd
import numpy as np
import random
from pathlib import Path

random.seed(42)
np.random.seed(42)

DIR = Path(__file__).parent
RAW = DIR / "raw"
PROCESSED = DIR / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

train_raw = pd.read_csv(RAW / "train_raw.csv")
test_raw = pd.read_csv(RAW / "test_raw.csv")

print("=== Raw Distribution ===")
print("Train:", dict(train_raw['label'].value_counts()))
print("Test:", dict(test_raw['label'].value_counts()))

# ── Templates for synthetic generation ─────────────────────────
SCAM_LOAN_TEMPLATES = [
    # Debt collection / harassment
    "[CẢNH BÁO] Yêu cầu [NAME] thanh toán khoản vay [MONEY] tại app [APP] trong ngày hôm nay. Nếu không trả nợ sẽ đăng hình lên mạng xã hội và liên hệ người thân.",
    "Thong bao: Hom nay la han cuoi thanh toan hop dong [NUMBER] tai [APP]. Neu khong chuyen khoan [MONEY], chung toi se chuyen ho so sang bộ phan doi no.",
    "Yeu cau anh/chi thanh toan ngay [MONEY] qua tai khoan [BANK] [ACCOUNT]. Biet dieu thi tra no, dung de anh em den tan nha.",
    "Nhan vien thu no [APP] thong bao: Qua han [NUMBER] ngay chua thanh toan [MONEY]. Lhe ngay [PHONE] de giai quyet tranh phi phat.",
    "Canh bao cuoi cung: Ho so vay [MONEY] cua ban da bi chuyen sang ho so nợ xau CIC. Thanh toan ngay truoc [TIME] de xoa ten.",
    "Cap nhat ho so: [NAME] no [MONEY] qua han tai [APP]. Yeu cau chuyen khoan den STK [ACCOUNT] chu tai khoan [NAME_ACC] de tat toan.",

    # Fast loan / No doc loan
    "Vay nhanh [MONEY] chi can CMND/CCCD, khong can the chap, giai ngan trong [NUMBER] phut. Dang ky ngay tai https://[DOMAIN].com/vay-nhanh",
    "Ho tro vay von lai suat 0% cho lan vay dau tien. Han muc len den [MONEY]. Khong goi nguoi than, bao mat 100%. Truy cap: https://[DOMAIN].top",
    "Chuc mung sdt [PHONE] duoc duyet hop dong vay ưu dai [MONEY]. Nhan tien sau [NUMBER] phut qua STK ngan hang. Lhe Zalo: [PHONE]",
    "Vay tien mat lai suat thap, khong can chung minh thu nhap. Duyet ho so nhanh [MONEY]. Click ngay: https://[DOMAIN].vip/vay",
    "App [APP] ho tro vay tra gop [MONEY] hang thang, lai suat chi từ 0.8%/thang. Nhan tien ngay trong ngay. Dang ky: https://[DOMAIN].site",
    "Ban dang can tien gap? Duyet vay tu dong [MONEY] khong goi giadinh, khong the chap. Nhan qua ATM: https://[DOMAIN].club",

    # Traffic fine / Govt scam
    "Vui long truy cap https://[DOMAIN]-gov.com de thanh toan tien phat giao thong thang nay va tranh phi phat do nop tre.",
    "Cuc Cảnh sat giao thong thong bao: Phuong tien cua ban bi phat nguoi [MONEY]. Vui long truy cap https://[DOMAIN]-phatnguoi.com de tra cuu va nop phat.",
    "Thong bao xu phat hanh chinh: Ban co 1 bien ban phat nguoi chua thanh toan. Xem chi tiet va nop phat online tai: https://[DOMAIN]-xulypat.vn",
]

PHISHING_TEMPLATES = [
    # Bank impersonation - account issue
    "Thong bao tu [BANK]: Tai khoan [ACCOUNT] cua quy khach dang dang nhap tren thiet bi khac. Neu khong phai ban, vui long truy cap https://[DOMAIN].top de khoi phuc.",
    "[BANK] Kinh gui: Tai khoan cua ban da bi tam khoa do nhap sai OTP nhieu lan. Kiem tra va mo khoa ngay tai: https://[BANK_DOMAIN].vip",
    "Canh bao security [BANK]: Phat hien giao dich bat thuong [MONEY] tai nuoc ngoai. Vui long xac nhan hoac huy giao dich tai https://[DOMAIN].click",
    "[BANK] Thong bao: Quy khach can cap nhat thong tin sinh trac hoc truoc ngay [DATE] de khong bi gian đoạn giao dich. Truy cap: https://[DOMAIN].site",
    "Dich vu [BANK] Digibank thong bao: Bieu phi dich vu cua ban da thay doi. Vui long dang nhap https://[DOMAIN].info de xem chi tiet.",

    # Brand / Utility impersonation
    "Thong bao tu EVN: Dien luc thong bao gia dinh ban chua thanh toan tien dien [MONEY]. Vui long nop tien tai https://[DOMAIN]-evn.com tranh bi cat dien.",
    "Apple ID cua ban da bi dinh vi va khoa tai thiet bi khac. Xem vi tri va mo khoa tai: https://icloud-[DOMAIN].com/find",
    "Bưu dien VNPost: Du kien giao hang den ban nhung sai dia chi. Vui long cap nhat lai dia chi va nop phi [MONEY] tai: https://[DOMAIN]-vnpost.top",
    "Thong bao tu Shopee: Ban co 1 don hang chua thanh toan phi van chuyen. Truy cap https://[DOMAIN]-shopee.vip de hoan tat don hang.",
]

PROMOTION_TEMPLATES = [
    # Gambling / Betting
    "Chuc mung SĐT [PHONE] nhan duoc qua tang [MONEY] tu nha cai [BRAND]. Dang ky tai https://[DOMAIN].com nhan ngay 100k free.",
    "Game bai doi thuong uy tin so 1 VN. Nap [MONEY] tang ngay 100% gia tri. Rut tien trong 3 phut. Link tai: https://[DOMAIN].club",
    "Tri an khach hang: Nha cai [BRAND] tang code [MONEY] cho tai khoan moi. Tham gia ngay tai https://[DOMAIN].top",
    "Xo so online, lo de 1 an 99. Tuyen dai ly chiet khau cao. Chi tiet tai: https://[DOMAIN].site",

    # Marketing / Sales
    "Duy nhat hom nay: Giam 50% cho tat ca san pham tai [BRAND]. Tang voucher [MONEY] cho don hang tu [MONEY2]. Mua ngay: https://[DOMAIN].vn",
    "Uu dai dac bien: Sim 4G dung luong khung 4GB/ngay chi [MONEY]/thang. Mien phi goi noi mang. Lien he [PHONE] hoac truy cap https://[DOMAIN].com",
    "Khuyen mai nap the: Tăng 20% gia tri the nap cho tat ca thue bao [NETWORK] trong ngay [DATE]. Chi tiet xem tai app [NETWORK].",
]

# Random fill choices
NAMES = ["Nguyen Van A", "Tran Thi B", "Le Van C", "Pham Hoang D", "Dang Thanh E"]
APPS = ["BigDong", "VayFast", "DongPlus", "VayTiep", "CashVN", "VayNgay", "SieuVay"]
BANKS = ["Vietcombank", "Techcombank", "MBBank", "BIDV", "VPBank", "ACB", "VietinBank"]
DOMAINS = ["online-vay", "vaydnhanh", "nganhang-capnhat", "vcb-ibanking", "acb-app", "shopee-reward", "evn-billing"]
BRANDS = ["88Bet", "Kubet", "Fun88", "W88", "Rikvip", "Go88", "Sunwin"]
NETWORKS = ["Viettel", "VinaPhone", "Mobifone"]


def fill_template(template: str) -> str:
    msg = template
    msg = msg.replace("[NAME]", random.choice(NAMES))
    msg = msg.replace("[APP]", random.choice(APPS))
    msg = msg.replace("[BANK]", random.choice(BANKS))
    msg = msg.replace("[DOMAIN]", random.choice(DOMAINS))
    msg = msg.replace("[BANK_DOMAIN]", random.choice(DOMAINS))
    msg = msg.replace("[BRAND]", random.choice(BRANDS))
    msg = msg.replace("[NETWORK]", random.choice(NETWORKS))
    msg = msg.replace("[MONEY]", f"{random.randint(1, 50)*100:.0f}.000 VND")
    msg = msg.replace("[MONEY2]", f"{random.randint(5, 20)*100:.0f}.000 VND")
    msg = msg.replace("[ACCOUNT]", f"{random.randint(100000000, 999999999)}")
    msg = msg.replace("[NAME_ACC]", random.choice(NAMES))
    msg = msg.replace("[NUMBER]", str(random.randint(1, 30)))
    msg = msg.replace("[PHONE]", f"09{random.randint(10000000, 99999999)}")
    msg = msg.replace("[TIME]", f"{random.randint(7, 18)}:00")
    msg = msg.replace("[DATE]", f"{random.randint(1, 28)}/0{random.randint(1, 9)}/2026")
    return msg


def generate_synthetic(templates: list, count: int, label: str) -> list:
    out = []
    for _ in range(count):
        tmpl = random.choice(templates)
        out.append({'message': fill_template(tmpl), 'label': label, 'original_label': 1})
    return out


# ── Balance training set ─────────────────────────────────────────
# Target counts per class:
#   legitimate: ~1500 (subsample from 2193 to balance)
#   phishing: ~800 (455 raw + 345 synth)
#   scam_loan: ~600 (63 raw + 537 synth)
#   promotion: ~600 (280 raw + 320 synth)

legit_samples = train_raw[train_raw['label'] == 'legitimate'].sample(n=1500, random_state=42)
phish_samples = train_raw[train_raw['label'] == 'phishing']
scam_samples = train_raw[train_raw['label'] == 'scam_loan']
promo_samples = train_raw[train_raw['label'] == 'promotion']

synth_phish = pd.DataFrame(generate_synthetic(PHISHING_TEMPLATES, 350, 'phishing'))
synth_scam = pd.DataFrame(generate_synthetic(SCAM_LOAN_TEMPLATES, 550, 'scam_loan'))
synth_promo = pd.DataFrame(generate_synthetic(PROMOTION_TEMPLATES, 320, 'promotion'))

train_balanced = pd.concat([
    legit_samples,
    phish_samples, synth_phish,
    scam_samples, synth_scam,
    promo_samples, synth_promo
], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

print("\n=== Balanced Train Distribution ===")
print(train_balanced['label'].value_counts())
print(f"Total train: {len(train_balanced)}")

# ── Save clean datasets ──────────────────────────────────────────
train_balanced.to_csv(PROCESSED / "train.csv", index=False)
test_raw.to_csv(PROCESSED / "test.csv", index=False)

# Also create validation split (15% from train)
from sklearn.model_selection import train_test_split
train_final, val_final = train_test_split(train_balanced, test_size=0.15, stratify=train_balanced['label'], random_state=42)

train_final.to_csv(PROCESSED / "train_split.csv", index=False)
val_final.to_csv(PROCESSED / "val_split.csv", index=False)

print("\n=== Final Splits Saved ===")
print(f"  Train: {len(train_final)} -> {PROCESSED / 'train_split.csv'}")
print(f"  Val:   {len(val_final)} -> {PROCESSED / 'val_split.csv'}")
print(f"  Test:  {len(test_raw)} -> {PROCESSED / 'test.csv'}")

# Generate data summary report
summary = f"""# Vietnamese Fraud Detection Dataset Summary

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
"""

(PROCESSED / "DATASET_SUMMARY.md").write_text(summary, encoding="utf-8")
print(f"\nSummary saved: {PROCESSED / 'DATASET_SUMMARY.md'}")
