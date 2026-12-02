# src/split_phrasebank.py
# What: drops duplicate sentences, then makes a stratified 80/20 train/test split.
# Why: the test set must stay untouched until final evaluation, and every model
#      (TF-IDF models AND FinBERT) must be scored on the SAME test sentences.
# Where: data layer, the last step before modeling.

import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/phrasebank/phrasebank_allagree.csv")

# Drop repeated sentences (keep the first copy)
before = len(df)
df = df.drop_duplicates(subset="sentence").reset_index(drop=True)
print(f"Dropped {before - len(df)} duplicates, {len(df)} rows left")

# 80% train / 20% test, keeping class proportions equal in both
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["label_name"],   # preserve class mix
    random_state=42,             # reproducible split
)

train_df.to_csv("data/phrasebank/train.csv", index=False)
test_df.to_csv("data/phrasebank/test.csv", index=False)

print("Train size:", len(train_df))
print("Test size:", len(test_df))
print("\nTrain class share:\n", train_df["label_name"].value_counts(normalize=True).round(3))
print("\nTest class share:\n", test_df["label_name"].value_counts(normalize=True).round(3))
