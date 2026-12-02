# Vietnamese Fraud Detection

Fine-tuned Vietnamese text classifier for detecting legitimate messages, phishing, loan scams, and promotional/scam messages.

## Results

Model: `vinai/phobert-base-v2` + class-weighted cross-entropy.

| Test set | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Clean | **96.15%** | **92.48%** | **96.14%** |
| Adversarial | **89.61%** | **77.33%** | **88.81%** |

Class-level results:

| Class | Clean F1 | Clean Recall | Adversarial F1 | Adversarial Recall |
|---|---:|---:|---:|---:|
| legitimate | 0.9761 | 0.9749 | 0.9326 | 0.9772 |
| phishing | 0.9103 | 0.9565 | 0.8397 | 0.7971 |
| scam_loan | 0.8462 | 0.7857 | 0.5366 | 0.3929 |
| promotion | 0.9667 | 0.9508 | 0.7843 | 0.6557 |

The adversarial set contains accent removal, URL obfuscation, spacing changes, and keyword obfuscation. `scam_loan` remains the main weakness.

## Dataset

The project uses `tocong/vietnamese-fraud-detection` on Kaggle, built from the Vietnamese SMS dataset published at [`trannguyenthaituan/vietnamese_sms_dataset`](https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset).

Classes:

- `legitimate`: legitimate service, bank, and public-information messages
- `phishing`: impersonation and credential/OTP theft
- `scam_loan`: loan, debt collection, fake traffic fines, and related scams
- `promotion`: gambling, fake rewards, marketing, and deposit scams

The training set combines collected messages with synthetic template augmentation for minority classes. Synthetic examples are marked by the data-generation script and must not be presented as fully real-world data.

Dataset files are available in `data/processed/`. Check source licensing before redistributing data or model weights.

## Repository layout

```text
data/processed/       processed CSV splits
notebooks/             Kaggle GPU training script
src/inference.py       local inference CLI and Python class
src/plot_results.py    confusion-matrix plotting utility
results/               recorded evaluation metrics and figures
docs/REPORT.md         technical report
requirements.txt       Python dependencies
```

## Kaggle training

1. Create a Kaggle Notebook.
2. Enable a T4/P100 GPU.
3. Add dataset `tocong/vietnamese-fraud-detection`.
4. Copy cells from `notebooks/training_phobert.py` into the notebook.
5. Run training and evaluation.
6. Download `/kaggle/working/phobert_weighted/best`.

The Kaggle environment uses `processing_class=tokenizer` for current Transformers versions. Weighted training uses `WeightedTrainer` and handles Kaggle `DataParallel`.

## Local inference

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run after downloading the model into `model_output/best`:

```bash
python -m src.inference model_output/best \
  "Tai khoan cua ban bi khoa, truy cap https://example.top de xac minh OTP"
```

Output contains predicted label, confidence, and all class scores.

## Rebuild data

```bash
python data/download_and_label.py
python data/balance_and_process.py
python data/create_adversarial_test.py
```

The first script downloads the source dataset and creates binary-to-four-class heuristic labels. The second balances training data with synthetic templates. The third creates the adversarial evaluation set.

## Limitations

- The source dataset has binary labels; four-class labels are derived through content heuristics.
- Minority classes include synthetic augmentation.
- Test data is small for `scam_loan` (28 examples).
- Adversarial transformations are simulated, not a complete threat model.
- This model is a research prototype, not a banking security control.
