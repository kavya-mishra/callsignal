
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, ConfusionMatrixDisplay

LABELS = ["negative", "neutral", "positive"]  # fixed order so all matrices match

files = {
    "TF-IDF + LogReg": "data/phrasebank/preds_tfidf_lr.csv",
    "TF-IDF + SVM": "data/phrasebank/preds_tfidf_svm.csv",
    "FinBERT": "data/phrasebank/preds_finbert.csv",
}

def get_pred_col(df):
    cols = [c for c in df.columns if c.startswith("pred_")]
    assert len(cols) == 1, f"expected one pred_ column, got {cols}"
    return cols[0]

dfs = {name: pd.read_csv(path) for name, path in files.items()}

base = dfs["FinBERT"]["label_name"].tolist()
for name, df in dfs.items():
    assert df["label_name"].tolist() == base, f"{name}: rows are not aligned"

os.makedirs("reports", exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
rows = []

for ax, (name, df) in zip(axes, dfs.items()):
    y_true = df["label_name"]
    y_pred = df[get_pred_col(df)]
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    print(name)
    print(cm, "\n")
    rows.append({
        "model": name,
        "accuracy": round(accuracy_score(y_true, y_pred), 3),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 3),
        "f1_negative": round(f1_score(y_true, y_pred, labels=["negative"], average="macro"), 3),
        "f1_neutral": round(f1_score(y_true, y_pred, labels=["neutral"], average="macro"), 3),
        "f1_positive": round(f1_score(y_true, y_pred, labels=["positive"], average="macro"), 3),
    })

plt.tight_layout()
plt.savefig("reports/confusion_matrices.png", dpi=150)

summary = pd.DataFrame(rows)
summary.to_csv("reports/model_comparison.csv", index=False)
print(summary.to_string(index=False))
