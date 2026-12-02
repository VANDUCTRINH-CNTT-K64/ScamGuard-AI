"""
Step 3: Create an Adversarial / Noisy Test Set to evaluate model robustness
against real-world evasion tactics (no accents, typo injection, obfuscated links).
"""
import pandas as pd
import re
import random
import unicodedata
from pathlib import Path

random.seed(42)

DIR = Path(__file__).parent / "processed"
test_df = pd.read_csv(DIR / "test.csv")

# ── Accent removal helper ──────────────────────────────────────────────
def remove_accents(text: str) -> str:
    text = unicodedata.normalize('NFD', text)
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
    return unicodedata.normalize('NFC', text).replace('đ', 'd').replace('Đ', 'D')

def inject_noise(text: str) -> str:
    """Simulate spam evasion techniques: remove accents, insert spaces, obfuscate links."""
    # 50% chance remove accents
    if random.random() < 0.6:
        text = remove_accents(text)

    # Obfuscate URLs: e.g., http://bank.com -> h_t_t_p://bank . com
    def obfuscate_url(m):
        url = m.group(0)
        url = url.replace(".", " . ").replace("://", " : // ")
        return url
    text = re.sub(r'https?://\S+', obfuscate_url, text)

    # Obfuscate keywords
    replacements = {
        'ngan hang': 'ngan.hang',
        'tai khoan': 'tai_khoan',
        'mat khau': 'm.a.t_k.h.a.u',
        'OTP': 'O T P',
        'vay': 'v.a.y',
    }
    for k, v in replacements.items():
        if random.random() < 0.4:
            text = text.replace(k, v)

    return text

# Create noisy test set
noisy_records = []
for _, row in test_df.iterrows():
    noisy_records.append({
        'message': inject_noise(row['message']),
        'label': row['label'],
        'original_message': row['message']
    })

noisy_df = pd.DataFrame(noisy_records)
noisy_df.to_csv(DIR / "test_adversarial.csv", index=False)

print(f"Created adversarial test set: {len(noisy_df)} rows -> {DIR / 'test_adversarial.csv'}")
print("\nSample noisy messages:")
for s in noisy_df[noisy_df['label'] != 'legitimate']['message'].head(5):
    print(f"  - {s}")
