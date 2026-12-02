# src/inspect_phrasebank.py
# What: sanity-checks the dataset before we model anything.
# Why: duplicates, blanks or odd lengths can silently inflate scores.
# Where: data layer, between loading and splitting.

import pandas as pd

df = pd.read_csv("data/phrasebank/phrasebank_allagree.csv")

# 1. Missing values
print("Missing values:\n", df.isna().sum(), "\n")

# 2. Exact duplicate sentences (could leak between train and test)
dupes = df.duplicated(subset="sentence").sum()
print("Duplicate sentences:", dupes)

# 3. Same sentence with conflicting labels would be a red flag
conflict = df.groupby("sentence")["label_name"].nunique()
print("Sentences with conflicting labels:", (conflict > 1).sum(), "\n")

# 4. Sentence length in words (TF-IDF and FinBERT both care about length)
df["n_words"] = df["sentence"].str.split().str.len()
print(df["n_words"].describe(), "\n")

# 5. Majority-class baseline: accuracy of always guessing 'neutral'
baseline = df["label_name"].value_counts(normalize=True).max()
print(f"Majority-class baseline accuracy: {baseline:.3f}\n")

# 6. Look at real examples from each class
for label in ["negative", "neutral", "positive"]:
    print(f"--- {label} ---")
    for s in df[df["label_name"] == label]["sentence"].sample(3, random_state=1):
        print("*", s)
