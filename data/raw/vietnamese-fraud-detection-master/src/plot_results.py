"""Plot confusion matrices from evaluation_results.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

LABELS = ["legitimate", "phishing", "scam_loan", "promotion"]


def plot(json_path: str, output_dir: str) -> None:
    data = json.loads(Path(json_path).read_text())
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for key, result in data.items():
        matrix = pd.DataFrame(result["cm"], index=LABELS, columns=LABELS)
        plt.figure(figsize=(7, 5))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False)
        plt.title(f"Confusion Matrix — {result['name']}")
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        plt.tight_layout()
        plt.savefig(out / f"confusion_matrix_{key}.png", dpi=180)
        plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("json_path")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    plot(args.json_path, args.output_dir)
