# src/tfidf_demo.py
# What: shows what TF-IDF actually produces on a tiny example.
# Why: so you can SEE the numbers before using it on real data.
# Where: learning-only script, not part of the final pipeline.

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sentences = [
    "Operating profit rose to EUR 13 mn",
    "Operating profit fell to EUR 5 mn",
    "Production is scheduled to start in April",
]

# lowercase=True makes "Profit" and "profit" the same word
vec = TfidfVectorizer(lowercase=True)
matrix = vec.fit_transform(sentences)   # learn vocabulary + weight each sentence

# Turn the sparse matrix into a readable table
table = pd.DataFrame(
    matrix.toarray(),
    columns=vec.get_feature_names_out(),
).round(2)

pd.set_option("display.width", 200)
print(table.T)   # transposed: one row per word
