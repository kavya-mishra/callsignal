import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, 'processing'))
sys.path.append(os.path.join(BASE_DIR, 'analysis'))

from text_processor import process_file
from sentiment_analyzer import SentimentAnalyzer

TRANSCRIPT_PATH = "data/raw/transcripts/Apple/2024_Q1_aapl.txt"

print("Loading transcript...")
result = process_file(TRANSCRIPT_PATH)
sentences = result['management_sentences'][:50]
print(f"Got {len(sentences)} sentences")

analyzer = SentimentAnalyzer()
scores = analyzer.analyze_sentences(sentences)

print(scores)
