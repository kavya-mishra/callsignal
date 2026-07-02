# test_sentiment.py
# This script tests our SentimentAnalyzer on a small sample of sentences.
# We use only 10 sentences here (not 50) to keep the first test fast.
# Goal: make sure FinBERT loads, scores correctly, and our aggregation makes sense.

from sentiment_analyzer import SentimentAnalyzer
import sys
import os

# This line lets Python find sentiment_analyzer.py even when
# running from inside the analysis/ folder
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


# --- Small test set: mix of clearly positive, negative, and neutral sentences ---
# These are realistic earnings call sentences so we can sanity-check FinBERT

test_sentences = [
    "We delivered record revenue this quarter, driven by strong demand across all segments.",
    "Our cloud business grew 40 percent year over year, exceeding our own expectations.",
    "We are confident in our ability to sustain double-digit growth going forward.",
    "We face significant headwinds from macroeconomic uncertainty and rising interest rates.",
    "Supply chain disruptions continue to pressure our margins and we expect this to persist.",
    "We are cautious about the outlook for the next two quarters given market volatility.",
    "The operator will now open the line for questions from analysts.",
    "Thank you for joining us today on this earnings call.",
    "We repurchased 2 billion dollars of stock this quarter as part of our capital return program.",
    "Our guidance for next quarter is revenue between 89 and 91 billion dollars.",
]

print("=" * 60)
print("CallSignal — Phase 4 Sentiment Test")
print("=" * 60)

# Load the model
analyzer = SentimentAnalyzer()

# Score each sentence individually so we can see what FinBERT thinks
print("\n--- Individual Sentence Scores ---\n")
for sentence in test_sentences:
    scores = analyzer.score_sentence(sentence)
    print(f"Sentence: {sentence[:70]}...")
    print(f"  Positive: {scores['positive']:.3f} | "
          f"Negative: {scores['negative']:.3f} | "
          f"Neutral: {scores['neutral']:.3f}")
    print()

# Now aggregate into document-level scores
print("\n--- Document-Level Scores ---\n")
summary = analyzer.analyze_sentences(test_sentences)

for key, value in summary.items():
    print(f"  {key}: {value}")

print("\n✅ Phase 4 test complete!")
