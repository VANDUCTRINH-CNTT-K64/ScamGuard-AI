from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.preprocessing import prepare_text

BASE = Path(__file__).parent
data_path = BASE / "data" / "combined_external_dataset.csv"
if not data_path.exists():
    data_path = BASE / "data" / "labeled_dataset.csv"
if not data_path.exists():
    data_path = BASE / "data" / "messages.csv"
data = pd.read_csv(data_path).dropna(subset=["text", "label"])
train, test = train_test_split(data, test_size=0.25, random_state=42, stratify=data["label"])
features = FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
    ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True)),
])
models = {
    "logistic": LogisticRegression(max_iter=1500, class_weight="balanced"),
    "naive_bayes": MultinomialNB(),
    "linear_svm": LinearSVC(class_weight="balanced"),
}
rows = []
for name, classifier in models.items():
    model = Pipeline([("features", features), ("classifier", classifier)])
    model.fit(train["text"].map(prepare_text), train["label"])
    pred = model.predict(test["text"].map(prepare_text))
    rows.append({
        "model": name,
        "accuracy": accuracy_score(test["label"], pred),
        "f1_macro": f1_score(test["label"], pred, average="macro", zero_division=0),
        "recall_scam": recall_score(test["label"], pred, labels=["scam"], average="macro", zero_division=0),
    })
result = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
(BASE / "reports").mkdir(exist_ok=True)
result.to_csv(BASE / "reports" / "model_comparison.csv", index=False)
print(result.to_string(index=False))
