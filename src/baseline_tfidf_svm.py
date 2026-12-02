# src/baseline_tfidf_svm.py
# What: trains TF-IDF + Linear SVM and evaluates it on the SAME test set.
# Why: same features as the LR baseline, different classifier, so any
#      difference in score comes from the classifier alone.
# Where: modeling layer. Writes predictions for later comparison.

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, f1_score, accuracy_score

train_df = pd.read_csv("data/phrasebank/train.csv")
test_df = pd.read_csv("data/phrasebank/test.csv")

model = Pipeline([
    # identical TF-IDF settings to the Logistic Regression model
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)),
    # class_weight="balanced" again so rare classes aren't ignored
    ("clf", LinearSVC(class_weight="balanced")),
])

model.fit(train_df["sentence"], train_df["label_name"])
preds = model.predict(test_df["sentence"])

print("Accuracy:", round(accuracy_score(test_df["label_name"], preds), 3))
print("Macro F1:", round(f1_score(test_df["label_name"], preds, average="macro"), 3))
print()
print(classification_report(test_df["label_name"], preds, digits=3))

out = test_df.copy()
out["pred_tfidf_svm"] = preds
out.to_csv("data/phrasebank/preds_tfidf_svm.csv", index=False)
