# Vietnamese Fraud Detection — Technical Report

## 1. Problem

Vietnamese users receive legitimate service notifications alongside phishing, loan, debt-collection, fake-fine, gambling, and reward messages. The objective is to classify each message into four categories:

1. `legitimate`
2. `phishing`
3. `scam_loan`
4. `promotion`

The project measures both normal classification quality and robustness against common message-obfuscation tactics.

## 2. Data

The project uses the Kaggle dataset `tocong/vietnamese-fraud-detection`. Its source is the Vietnamese SMS dataset `trannguyenthaituan/vietnamese_sms_dataset`, which contains anonymized Vietnamese SMS messages.

The original source provides binary labels. We derive four labels with keyword and URL heuristics, then augment minority classes with Vietnamese templates. This design creates a usable research prototype, but it introduces label noise and synthetic-data bias.

| Split | Rows |
|---|---:|
| Train | 2,990 |
| Validation | 528 |
| Clean test | 597 |
| Adversarial test | 597 |

The training distribution is:

| Class | Train |
|---|---:|
| legitimate | 1,275 |
| phishing | 684 |
| scam_loan | 521 |
| promotion | 510 |

The clean test set is imbalanced by design and contains only 28 `scam_loan` examples. Interpret minority-class metrics with this limitation in mind.

## 3. Model

The classifier fine-tunes `vinai/phobert-base-v2` with a four-class sequence-classification head.

Main settings:

- Maximum sequence length: 256 tokens
- Learning rate: `2e-5`
- Batch size: 16
- Epochs: 5
- Weight decay: `0.01`
- Best checkpoint: highest validation Macro-F1
- GPU: Kaggle GPU

The weighted experiment uses weighted cross-entropy. For class `c`, the weight is:

```text
w_c = N / (K × n_c)
```

where `N` is the training-set size, `K` is the number of classes, and `n_c` is the number of training examples for class `c`.

## 4. Evaluation

### 4.1 Aggregate metrics

| Test set | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Clean | 0.9615 | 0.9248 | 0.9614 |
| Adversarial | 0.8961 | 0.7733 | 0.8881 |

### 4.2 Clean test

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| legitimate | 0.9772 | 0.9749 | 0.9761 | 439 |
| phishing | 0.8684 | 0.9565 | 0.9103 | 69 |
| scam_loan | 0.9167 | 0.7857 | 0.8462 | 28 |
| promotion | 0.9831 | 0.9508 | 0.9667 | 61 |

Confusion matrix, rows actual and columns predicted:

```text
              legitimate  phishing  scam_loan  promotion
legitimate           428          8          2          1
phishing               3         66          0          0
scam_loan              4          2         22          0
promotion              3          0          0         58
```

### 4.3 Adversarial test

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| legitimate | 0.8919 | 0.9772 | 0.9326 | 439 |
| phishing | 0.8871 | 0.7971 | 0.8397 | 69 |
| scam_loan | 0.8462 | 0.3929 | 0.5366 | 28 |
| promotion | 0.9756 | 0.6557 | 0.7843 | 61 |

Confusion matrix, rows actual and columns predicted:

```text
              legitimate  phishing  scam_loan  promotion
legitimate           429          7          2          1
phishing              14         55          0          0
scam_loan             17          0         11          0
promotion             21          0          0         40
```

## 5. Findings

Class-weighted training improves clean-set minority performance. `scam_loan` reaches 0.7857 recall and 0.8462 F1 on the clean test set. The model detects phishing with 0.9565 recall.

Robustness drops under obfuscation. Adversarial Macro-F1 falls from 0.9248 to 0.7733. `scam_loan` recall falls to 0.3929, while `promotion` recall falls to 0.6557. The model often maps obfuscated scam messages to `legitimate` because removing accents and breaking keywords changes the input distribution.

## 6. Limitations

- Four-class labels are heuristic conversions from a binary source label.
- Synthetic augmentation can make the classifier learn templates rather than general scam behavior.
- The clean test set has few `scam_loan` examples.
- The adversarial generator does not cover all Unicode, URL, or spelling attacks.
- Results should not be treated as production fraud-detection guarantees.

## 7. Next experiments

1. Add real annotated Vietnamese scam messages, especially loan/debt messages.
2. Add accent-free and obfuscated variants to training data rather than only testing them.
3. Compare class weighting against focal loss and calibrated decision thresholds.
4. Use group-aware splitting by campaign/domain to reduce near-duplicate leakage.
5. Report bootstrap confidence intervals for Macro-F1 and minority-class recall.
6. Evaluate on a temporally newer holdout set.
