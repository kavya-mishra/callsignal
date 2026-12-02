# src/load_phrasebank.py
# What: downloads the original Financial PhraseBank zip and builds a clean CSV.
# Why: the 'datasets' library no longer supports this dataset's loading script,
#      so we read the raw files ourselves. A local CSV also means every later
#      step uses exactly the same data.
# Where: data layer, the first stage of the Stage 1 pipeline.

import zipfile
import pandas as pd
from huggingface_hub import hf_hub_download

# Download the zip from the dataset repo (cached after the first time).
# We try two repo names in case one has been moved.
zip_path = None
for repo in ["takala/financial_phrasebank", "financial_phrasebank"]:
    try:
        zip_path = hf_hub_download(
            repo_id=repo,
            repo_type="dataset",
            filename="data/FinancialPhraseBank-v1.0.zip",
        )
        break
    except Exception as e:
        print(f"Could not download from {repo}: {type(e).__name__}")

if zip_path is None:
    raise SystemExit("Download failed from both repos. Send me the messages above.")

# Pick the file where ALL annotators agreed
rows = []
with zipfile.ZipFile(zip_path) as z:
    target = [n for n in z.namelist() if "AllAgree" in n and n.endswith(".txt")][0]
    print("Reading:", target)
    # The files are old-style text, so we decode as latin-1
    text = z.read(target).decode("latin-1")

# Each line looks like: "sentence text@positive"
for line in text.splitlines():
    line = line.strip()
    if not line:
        continue
    sentence, label = line.rsplit("@", 1)  # split on the LAST '@'
    rows.append({"sentence": sentence, "label_name": label})

df = pd.DataFrame(rows)

# Also add numeric labels (same coding as the Hugging Face version)
label_map = {"negative": 0, "neutral": 1, "positive": 2}
df["label"] = df["label_name"].map(label_map)

# Save locally (index=False avoids an extra row-number column)
df.to_csv("data/phrasebank/phrasebank_allagree.csv", index=False)

print(df.shape)
print(df["label_name"].value_counts())
print(df.head())
