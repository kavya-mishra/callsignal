
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, f1_score, accuracy_score

MODEL_NAME = "ProsusAI/finbert"
test_df = pd.read_csv("data/phrasebank/test.csv")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()  # inference mode (turns off dropout)

id2label = {i: l.lower() for i, l in model.config.id2label.items()}

sentences = test_df["sentence"].tolist()
preds = []
probs_all = []

BATCH = 16
for start in range(0, len(sentences), BATCH):
    batch = sentences[start:start + BATCH]
    enc = tokenizer(batch, padding=True, truncation=True,
                    max_length=128, return_tensors="pt")
    with torch.no_grad():  # no gradients needed, saves memory
        logits = model(**enc).logits
    probs = torch.softmax(logits, dim=1)  # logits -> probabilities
    idx = probs.argmax(dim=1).tolist()
    preds.extend([id2label[i] for i in idx])
    probs_all.extend(probs.tolist())

print("Accuracy:", round(accuracy_score(test_df["label_name"], preds), 3))
print("Macro F1:", round(f1_score(test_df["label_name"], preds, average="macro"), 3))
print()
print(classification_report(test_df["label_name"], preds, digits=3))

out = test_df.copy()
out["pred_finbert"] = preds

for i in range(len(id2label)):
    out["p_" + id2label[i]] = [p[i] for p in probs_all]
out.to_csv("data/phrasebank/preds_finbert.csv", index=False)
