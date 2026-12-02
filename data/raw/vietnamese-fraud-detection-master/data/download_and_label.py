"""
Step 1: Download Vietnamese SMS Dataset + re-label into 4 classes.

Label mapping based on content analysis:
  - 0 (legit)    → legitimate
  - 1 (spam) + bank/OTP keywords → phishing
  - 1 (spam) + loan/debt keywords → scam_loan
  - 1 (spam) + promo/gambling keywords → promotion
  - 1 (spam) + unclear → heuristic fallback
"""
import pandas as pd
import re
from pathlib import Path
from datasets import load_dataset

OUT = Path(__file__).parent / "raw"
OUT.mkdir(parents=True, exist_ok=True)

# ── Download ──────────────────────────────────────────────
ds = load_dataset("trannguyenthaituan/vietnamese_sms_dataset", trust_remote_code=True)
full_df = ds['full'].to_pandas()
test_df = ds['test'].to_pandas()

print(f"Full: {len(full_df)}, Test: {len(test_df)}")

# ── Keyword rules for re-labeling spam (label=1) ─────────
PHISHING_KW = [
    # bank impersonation
    r'ngan\s*hang|bank|techcom|vietcom|bidv|agribank|sacombank|mb\s*bank|vp\s*bank|tp\s*bank|vietin|acb|hdbank|shb|vib',
    # fake login / OTP / account
    r'tai\s*khoan|dang\s*nhap|otp|xac\s*(minh|thuc)|mat\s*khau|doi\s*mat\s*khau',
    # suspicious URL patterns
    r'https?://\S+\.(top|vip|club|live|buzz|click|xyz|work|icu|link|fun|top)',
    # urgency around account
    r'khoa\s*tai\s*khoan|bi\s*khoa|cap\s*nhat|xac\s*thuc',
    # fake bank priority/points
    r'priority|doi\s*diem|point.*het\s*han',
]

SCAM_LOAN_KW = [
    # loan / debt
    r'vay\s*ti[eê]n|kho[aả]n\s*vay|tra\s*n[oồ]|n[oồ]\s*ti[eê]n|lai\s*su[aậ]t',
    r'thanh\s*to[aá]n\s*(ti[eê]n\s*)?ph[aạ]t|ph[aạ]t\s*qua\s*h[aạn]',
    r'giao\s*th[oông]|cu[cộ]ng\s*giao\s*th[oông]',
    # collection pressure
    r'ghi\s*n[o Nh]ơ|n[o Nh]ơ\s*qu[aá]|chu[yệ]n\s*kho[aả]n\s*ngay',
    # gambling / crypto / investment
    r'casino|slot|n[o Nh]h[aà]i|đ[aá]nh\s*b[aạ]c|cá\s*c[uộ]c|b[oồ]i\s*th[uở]ng',
    r'ti[n Nh]h\s*đ[oọ]ng|bitcoin|crypto|usdt|trade|invest',
    # fake apps / downloads
    r't[aai]i\s*app|download\s*app|ứng\s*dụng',
]

PROMO_KW = [
    # marketing
    r'khuy[ếe]n\s*m[aai]|gi[ảa]m\s*gi[aá]|[uư]u\s*đ[aai]|sale|flash\s*sale',
    r'gi[aả]i\s*th[uở]ng|tr[uở]ng\s*th[uở]ng|qu[aà]\s*t[aả]ng|li[xií]',
    r'm[uư]a\s*s[aam]|t[aang]ng\s*d[oọ]anh\s*th[uở]|ch[iê]n\s*dịch',
    # free offers
    r'n[o Nh]h[aận]\s*(ngay|free)|t[aang]ng\s*(free|mi[eê]n\s*ph[ií])',
    r'đ[o Nh]ng\s*k[yý]\s*k[yý]\s*g[eê]t|t[aai]i\s*l[eê]n',
]

def classify_spam(msg: str) -> str:
    """Classify a spam message into sub-category."""
    lower = msg.lower()

    # Check phishing first (highest priority)
    for kw in PHISHING_KW:
        if re.search(kw, lower):
            return "phishing"

    # Check scam/loan
    for kw in SCAM_LOAN_KW:
        if re.search(kw, lower):
            return "scam_loan"

    # Check promotion
    for kw in PROMO_KW:
        if re.search(kw, lower):
            return "promotion"

    # Fallback: if it has a URL, likely phishing
    if re.search(r'https?://', lower):
        return "phishing"

    # Remaining spam: heuristic based on content
    # Fake messages, random text, etc → promotion (catch-all)
    return "promotion"


def relabel_df(df: pd.DataFrame) -> pd.DataFrame:
    """Re-label binary dataset into 4 classes."""
    records = []
    for _, row in df.iterrows():
        if row['label'] == 0:
            label = "legitimate"
        else:
            label = classify_spam(row['message'])
        records.append({
            'message': row['message'],
            'label': label,
            'original_label': row['label'],
        })
    return pd.DataFrame(records)


# ── Re-label ──────────────────────────────────────────────
full_relabel = relabel_df(full_df)
test_relabel = relabel_df(test_df)

print("\n=== Re-labeled Distribution ===")
print("FULL dataset:")
print(full_relabel['label'].value_counts())
print(f"\nTEST dataset:")
print(test_relabel['label'].value_counts())

# Show samples per new label
for label in ['legitimate', 'phishing', 'scam_loan', 'promotion']:
    samples = full_relabel[full_relabel['label'] == label]['message'].head(3).tolist()
    print(f"\n[{label}] ({len(full_relabel[full_relabel['label']==label])} samples):")
    for s in samples:
        print(f"  - {s[:120]}")

# ── Save ──────────────────────────────────────────────────
full_relabel.to_csv(OUT / "train_raw.csv", index=False)
test_relabel.to_csv(OUT / "test_raw.csv", index=False)
print(f"\nSaved: {OUT / 'train_raw.csv'}")
print(f"Saved: {OUT / 'test_raw.csv'}")
