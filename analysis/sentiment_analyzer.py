# sentiment_analyzer.py
# This is the brain of Phase 4.
# It loads FinBERT (a financial-domain BERT model) and scores sentences.
# For each sentence, FinBERT returns three probabilities: positive, negative, neutral.
# We then combine those into meaningful scores like bullishness, confidence, etc.

from transformers import pipeline
import numpy as np


class SentimentAnalyzer:
    def __init__(self):
        # Load FinBERT — this will download ~400MB the first time
        # 'financial_phrasebank' trained model understands financial language
        print("Loading FinBERT model... (first time takes a minute)")
        self.finbert = pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            tokenizer="ProsusAI/finbert",
            top_k=None  # Return all 3 labels (positive, negative, neutral)
        )
        print("Model loaded successfully!")

    def score_sentence(self, sentence):
        """
        Takes one sentence, returns a dict of scores from FinBERT.
        FinBERT gives: positive, negative, neutral probabilities (sum to 1.0)
        """
        # FinBERT can only handle ~512 tokens, so truncate long sentences
        if len(sentence) > 512:
            sentence = sentence[:512]

        result = self.finbert(sentence)[0]  # [0] because we pass one sentence

        # Convert list of {label, score} dicts into a simple dict
        scores = {item['label']: item['score'] for item in result}

        return {
            'positive': scores.get('positive', 0),
            'negative': scores.get('negative', 0),
            'neutral':  scores.get('neutral', 0)
        }

    def analyze_sentences(self, sentences):
        """
        Takes a list of sentences.
        Scores each one, then aggregates into document-level signals.
        Returns a summary dict with bullishness, confidence, etc.
        """
        if not sentences:
            return None

        all_scores = []

        for i, sentence in enumerate(sentences):
            score = self.score_sentence(sentence)
            all_scores.append(score)

            # Print progress every 10 sentences so you know it's working
            if (i + 1) % 10 == 0:
                print(f"  Scored {i + 1}/{len(sentences)} sentences...")

        # --- Aggregate into document-level scores ---

        # Average positive score across all sentences
        avg_positive = np.mean([s['positive'] for s in all_scores])

        # Average negative score across all sentences
        avg_negative = np.mean([s['negative'] for s in all_scores])

        # Average neutral score
        avg_neutral = np.mean([s['neutral'] for s in all_scores])

        # Bullishness: how much more positive than negative?
        # Range: -1 (very bearish) to +1 (very bullish)
        bullishness = avg_positive - avg_negative

        # Confidence: how often does the model feel strongly either way?
        # High neutral = uncertain/vague language = low confidence
        confidence = 1 - avg_neutral

        # Uncertainty: inverse of confidence
        uncertainty = avg_neutral

        # Risk: driven by negative sentiment
        risk = avg_negative

        return {
            'bullishness':  round(bullishness, 4),
            'confidence':   round(confidence, 4),
            'uncertainty':  round(uncertainty, 4),
            'risk':         round(risk, 4),
            'avg_positive': round(avg_positive, 4),
            'avg_negative': round(avg_negative, 4),
            'avg_neutral':  round(avg_neutral, 4),
            'sentences_scored': len(all_scores)
        }
