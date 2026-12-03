CallSignal

AI-powered earnings call analysis + market reaction prediction.

What is this?

A project where I'm trying to figure out if the way company execs talk during earnings calls (tone, confidence, hedging, what topics they bring up) actually tells you anything about how the stock moves afterward.

Basically: can you read the vibes of a call and predict if the market reacts well or badly?

This is a learning project, I'm a beginner going from basic Python/SQL into real NLP + ML, so it's built slowly, phase by phase, with an emphasis on actually understanding what's happening instead of copy-pasting a pipeline together. I'm also planning to use this for internship interviews, so I want to be able to explain every part of it, not just point at a repo.

The idea

Given a transcript + ticker + earnings date, the system should spit out:

Sentiment scores — bullishness, confidence, uncertainty, risk
Topics discussed — growth, AI, revenue, guidance, competition, risk
A prediction — will the stock react positively or negatively (maybe with a probability, like 72% positive / 28% negative)

All of that gets pulled together into a Streamlit dashboard showing the predicted reaction next to what actually happened.

Tech stack

Keeping it simple on purpose — no Docker/Kubernetes/Airflow/Spark, just:

pandas / numpy for data wrangling
scikit-learn for the models (logistic regression, SVM)
sentence-transformers / FinBERT for the NLP side
yfinance for stock data
Streamlit for the app
matplotlib / plotly for charts
How it's being built

Going through this in phases so I don't get overwhelmed or skip the fundamentals:

Project setup
Collect earnings call transcripts
Clean and process the text
Sentiment analysis (FinBERT etc.)
Feature engineering
Build the market reaction dataset (stock returns → labels)
Train models and compare them
Interpretability — which signals actually mattered
Streamlit dashboard
Resume/interview prep



Folder structure

callsignal/
├── data/
│   ├── raw/           # transcripts, raw stock data
│   ├── processed/     # cleaned + feature-engineered
│   └── phrasebank/    # Financial PhraseBank test set + model predictions
├── notebooks/         # experiments
├── src/               # actual code/modules (baselines, FinBERT, error analysis)
├── reports/           # model comparison, confusion matrices, error analysis
├── models/            # saved trained models
├── app/               # streamlit dashboard
└── requirements.txt

## Stage 1: Financial sentiment benchmark (done)

Before touching earnings calls, I benchmarked sentiment models on Financial PhraseBank
(sentences labeled positive / neutral / negative) to see what works and where it fails.

| Model                        | Accuracy | F1    |
|------------------------------|----------|-------|
| TF-IDF + Logistic Regression | 0.896    | 0.863 |
| TF-IDF + SVM                 | 0.912    | 0.882 |
| FinBERT (pretrained)         | 0.969    | 0.959 |

Test set: 452 sentences.

Findings
- FinBERT's errors are mostly neutral sentences it reads as positive/negative (11 of 14).
- All three models confuse direction with valence: "net loss widened" gets read as
  positive, "unit costs fell" as negative.
- TF-IDF can't handle numeric comparisons ("slid from 91 to 86"); FinBERT mostly can.
- FinBERT is less confident when wrong (0.78 vs 0.93). Flagging predictions below 0.8
  confidence reviews 5% of the data and catches 7 of 14 errors.

Caveats
- FinBERT was likely trained on PhraseBank, so the comparison is not fully fair.
- Only 14 FinBERT errors, so small differences (e.g. LR vs SVM) are within noise.
- The confidence threshold was examined on the test set.

Code: `src/`, error analysis in `reports/error_analysis.csv`.


Not financial advice, obviously. This is a learning project, not a trading tool.
