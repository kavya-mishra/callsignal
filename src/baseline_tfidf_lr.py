
import os
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, accuracy_score

for f in ["data/phrasebank/train.csv", "data/phrasebank/test.csv"]:
    if not os.path.exists(f):
        raise SystemExit(f"Missing {f}. Run: python src/split_phrasebank.py")

train_df = pd.read_csv("data/phrasebank/train.csv")
test_df = pd.read_csv("data/phrasebank/test.csv")

model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

model.fit(train_df["sentence"], train_df["label_name"])

preds = model.predict(test_df["sentence"])

print("Accuracy:", round(accuracy_score(test_df["label_name"], preds), 3),
      "(majority baseline is about 0.614)")
print("Macro F1:", round(
    f1_score(test_df["label_name"], preds, average="macro"), 3))
print()
print(classification_report(test_df["label_name"], preds, digits=3))

# Save predictions and the model itself
out = test_df.copy()
out["pred_tfidf_lr"] = preds
out.to_csv("data/phrasebank/preds_tfidf_lr.csv", index=False)
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/tfidf_lr.joblib")

vocab = model.named_steps["tfidf"].get_feature_names_out()
clf = model.named_steps["clf"]
for i, cls in enumerate(clf.classes_):
    top = clf.coef_[i].argsort()[-8:][::-1]
    print(f"Top words for {cls}:", [vocab[j] for j in top])
