CallSignal

AI-powered earnings call analysis + market reaction prediction.

What is this?

A project where I'm trying to figure out if the way company execs talk during earnings calls (tone, confidence, hedging, what topics they bring up) actually tells you anything about how the stock moves afterward.

Basically: can you read the vibes of a call and predict if the market reacts well or badly?

This is a learning project — I'm a beginner going from basic Python/SQL into real NLP + ML, so it's built slowly, phase by phase, with an emphasis on actually understanding what's happening instead of copy-pasting a pipeline together. I'm also planning to use this for internship interviews, so I want to be able to explain every part of it, not just point at a repo.

The idea

Given a transcript + ticker + earnings date, the system should spit out:

Sentiment scores — bullishness, confidence, uncertainty, risk
Topics discussed — growth, AI, revenue, guidance, competition, risk
A prediction — will the stock react positively or negatively (maybe with a probability, like 72% positive / 28% negative)

All of that gets pulled together into a Streamlit dashboard showing the predicted reaction next to what actually happened.

Tech stack

Keeping it simple on purpose — no Docker/Kubernetes/Airflow/Spark, just:

pandas / numpy for data wrangling
scikit-learn for the models (logistic regression, random forest, XGBoost)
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

Right now I'm at: Phase 1 (project setup).

Folder structure

Still getting set up, but roughly:

callsignal/
├── data/
│   ├── raw/           # transcripts, raw stock data
│   └── processed/     # cleaned + feature-engineered
├── notebooks/         # experiments
├── src/                # actual code/modules
├── models/             # saved trained models
├── app/                # streamlit dashboard
└── requirements.txt
Note

Not financial advice, obviously. This is a learning project, not a trading tool.
