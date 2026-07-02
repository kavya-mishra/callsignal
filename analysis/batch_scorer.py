import sys
import os
import csv
import time
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, "processing"))
sys.path.append(os.path.join(BASE_DIR, "analysis"))

from text_processor import process_file
from sentiment_analyzer import SentimentAnalyzer

TRANSCRIPTS_DIR = os.path.join(BASE_DIR, "data", "raw", "transcripts")
OUTPUT_CSV = os.path.join(BASE_DIR, "data", "sentiment_scores.csv")
SENTENCES_PER_TRANSCRIPT = 50
FIELDNAMES = ["company","ticker","year","quarter","bullishness","confidence","uncertainty","risk","avg_positive","avg_negative","avg_neutral","sentences_scored","file_path"]

def get_already_scored(output_csv):
    already_scored = set()
    if os.path.exists(output_csv):
        with open(output_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                already_scored.add(row["file_path"])
    return already_scored

def parse_filename(filename):
    name = filename.replace(".txt", "")
    parts = name.split("_")
    if len(parts) != 3:
        return None
    year, quarter, ticker = parts
    if not year.isdigit():
        return None
    return {"year": int(year), "quarter": quarter.upper(), "ticker": ticker.lower()}

def collect_all_transcripts(transcripts_dir):
    all_files = []
    for company_folder in sorted(Path(transcripts_dir).iterdir()):
        if not company_folder.is_dir():
            continue
        for txt_file in sorted(company_folder.glob("*.txt")):
            parsed = parse_filename(txt_file.name)
            if parsed is None:
                continue
            all_files.append({
                "company": company_folder.name,
                "ticker": parsed["ticker"],
                "year": parsed["year"],
                "quarter": parsed["quarter"],
                "file_path": str(txt_file)
            })
    return all_files

def main():
    print("=" * 60)
    print("CallSignal - Batch Sentiment Scorer")
    print("=" * 60)

    all_transcripts = collect_all_transcripts(TRANSCRIPTS_DIR)
    print("Found " + str(len(all_transcripts)) + " transcripts")

    already_scored = get_already_scored(OUTPUT_CSV)
    remaining = [t for t in all_transcripts if t["file_path"] not in already_scored]
    print("Already scored: " + str(len(already_scored)))
    print("Remaining: " + str(len(remaining)))

    if not remaining:
        print("All transcripts already scored!")
        return

    print("\nLoading FinBERT model...")
    analyzer = SentimentAnalyzer()
    print("Model ready!\n")

    csv_exists = os.path.exists(OUTPUT_CSV)
    csv_file = open(OUTPUT_CSV, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
    if not csv_exists:
        writer.writeheader()

    total = len(remaining)
    start_time = time.time()

    for i, transcript in enumerate(remaining, 1):
        try:
            company = transcript["company"]
            year = transcript["year"]
            quarter = transcript["quarter"]
            elapsed = time.time() - start_time
            if i > 1:
                eta_minutes = ((elapsed / (i - 1)) * (total - i + 1)) / 60
                print("[" + str(i) + "/" + str(total) + "] " + company + " " + str(year) + " " + quarter + " | ETA: " + str(round(eta_minutes, 1)) + " min")
            else:
                print("[" + str(i) + "/" + str(total) + "] " + company + " " + str(year) + " " + quarter)

            result = process_file(transcript["file_path"])
            sentences = result["management_sentences"][:SENTENCES_PER_TRANSCRIPT]

            if not sentences:
                print("  Warning: No sentences found, skipping")
                continue

            scores = analyzer.analyze_sentences(sentences)

            if scores is None:
                print("  Warning: Scoring returned None, skipping")
                continue

            row = {
                "company": company,
                "ticker": transcript["ticker"],
                "year": year,
                "quarter": quarter,
                "bullishness": float(scores["bullishness"]),
                "confidence": float(scores["confidence"]),
                "uncertainty": float(scores["uncertainty"]),
                "risk": float(scores["risk"]),
                "avg_positive": float(scores["avg_positive"]),
                "avg_negative": float(scores["avg_negative"]),
                "avg_neutral": float(scores["avg_neutral"]),
                "sentences_scored": scores["sentences_scored"],
                "file_path": transcript["file_path"]
            }

            writer.writerow(row)
            csv_file.flush()

        except Exception as e:
            print("  ERROR on " + str(transcript["company"]) + " " + str(transcript["year"]) + ": " + str(e))
            continue

    csv_file.close()
    total_time = (time.time() - start_time) / 60
    print("\nDone! " + str(round(total_time, 1)) + " minutes total")
    print("Saved to: " + OUTPUT_CSV)

if __name__ == "__main__":
    main()
