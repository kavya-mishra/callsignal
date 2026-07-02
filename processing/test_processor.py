# test_processor.py

from text_processor import process_file

result = process_file('../data/raw/transcripts/Apple/2024_Q1_aapl.txt')

print("=== SUMMARY (first 300 chars) ===")
print(result['summary_text'][:300])
print()

print("=== MANAGEMENT SPEECH (first 300 chars) ===")
print(result['management_text'][:300])
print()

print("=== ANALYST SPEECH (first 300 chars) ===")
print(result['analyst_text'][:300])
print()

print(f"=== SUMMARY SENTENCES: {len(result['summary_sentences'])} ===")
print(f"=== MANAGEMENT SENTENCES: {len(result['management_sentences'])} ===")
print()

print("First 3 management sentences:")
for i, s in enumerate(result['management_sentences'][:3]):
    print(f"  [{i+1}] {s}")
