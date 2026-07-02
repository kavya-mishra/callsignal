# src/data_loader.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: Walk the Kaggle dataset folder structure, read every
#          transcript, parse metadata from filenames, and produce
#          one clean DataFrame saved to data/processed/.
#
# INPUT STRUCTURE:
#   data/raw/transcripts/
#       AMD/
#           2017_Q4_amd.txt
#           2018_Q1_amd.txt
#       Apple/
#           2017_Q4_apple.txt
#           ...
#
# OUTPUT: data/processed/transcripts.csv
#   columns: company, ticker, year, quarter, earnings_date,
#            filename, transcript_text
# ─────────────────────────────────────────────────────────────

import os
import re
import pandas as pd

# ── Configuration ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw", "transcripts")
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "processed", "transcripts.csv")


# ── Step 1: Parse metadata from a filename ────────────────────
def parse_filename(filename: str) -> dict | None:
    """
    Extract year, quarter, and ticker from a filename like:
        '2017_Q4_amd.txt'  →  year=2017, quarter='Q4', ticker='AMD'

    We use a 'regular expression' (regex) to do this.
    Think of regex as a search pattern for text.

    The pattern below means:
        (\d{4})  → exactly 4 digits  (the year)
        _        → literal underscore
        (Q\d)    → letter Q + one digit  (the quarter)
        _        → literal underscore
        (.+)     → anything after that  (the ticker/company name)
        \.txt    → ends with .txt

    Returns a dict with year, quarter, ticker — or None if no match.
    """
    # Remove the .txt extension first
    name = filename.replace(".txt", "")

    # Apply the pattern
    pattern = r"^(\d{4})_(Q\d)_(.+)$"
    match = re.match(pattern, name, re.IGNORECASE)

    if not match:
        # Filename doesn't follow expected pattern — skip it
        return None

    year = int(match.group(1))    # e.g. 2017
    quarter = match.group(2).upper()  # e.g. 'Q4'
    ticker = match.group(3).upper()  # e.g. 'AMD'

    return {"year": year, "quarter": quarter, "ticker": ticker}


# ── Step 2: Convert year + quarter to an approximate date ─────
def quarter_to_date(year: int, quarter: str) -> str:
    """
    Earnings calls happen near the end of each quarter.
    We approximate the date as the last month of the quarter.

    Q1 ends March  → use March 31
    Q2 ends June   → use June 30
    Q3 ends Sept   → use September 30
    Q4 ends Dec    → use December 31

    This gives us a date we can use later to fetch stock prices.
    It won't be exact — in Phase 6 we'll refine this with real
    earnings dates from yfinance.

    Returns a string like '2017-12-31'
    """
    quarter_end_month = {
        "Q1": "03-31",
        "Q2": "06-30",
        "Q3": "09-30",
        "Q4": "12-31"
    }

    month_day = quarter_end_month.get(quarter, "12-31")
    return f"{year}-{month_day}"


# ── Step 3: Read one transcript file ──────────────────────────
def read_transcript(filepath: str) -> str:
    """
    Read a .txt file and return its text content.
    'utf-8' handles special characters like em-dashes.
    'errors=replace' prevents crashes on weird characters.
    """
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


# ── Step 4: Walk all folders and build the DataFrame ──────────
def load_all_transcripts() -> pd.DataFrame:
    """
    Main function. Walks every company folder, reads every .txt
    file, parses the filename, and collects everything into one
    big list of records — then converts to a DataFrame.
    """
    records = []      # will hold one dict per transcript
    skipped = 0       # count files we couldn't parse

    print(f"Scanning: {RAW_DIR}\n")

    # os.walk visits every subfolder recursively
    # root     = current folder path
    # dirs     = subfolders inside root
    # files    = files inside root
    for root, dirs, files in os.walk(RAW_DIR):

        # The company name is the folder name
        company = os.path.basename(root)

        # Skip the top-level transcripts folder itself
        if root == RAW_DIR:
            continue

        txt_files = [f for f in files if f.endswith(".txt")]

        if not txt_files:
            continue

        print(f"  {company}: {len(txt_files)} files")

        for filename in sorted(txt_files):
            # Parse year/quarter/ticker from filename
            meta = parse_filename(filename)

            if meta is None:
                print(f"    SKIPPED (unexpected name): {filename}")
                skipped += 1
                continue

            # Read the actual transcript text
            filepath = os.path.join(root, filename)
            text = read_transcript(filepath)

            # Build approximate earnings date from year + quarter
            approx_date = quarter_to_date(meta["year"], meta["quarter"])

            # Store everything as one record
            records.append({
                "company":          company,
                "ticker":           meta["ticker"],
                "year":             meta["year"],
                "quarter":          meta["quarter"],
                "earnings_date":    approx_date,
                "filename":         filename,
                "transcript_text":  text,
            })

    # Convert list of dicts → DataFrame
    df = pd.DataFrame(records)

    # Sort by ticker and date so it's easy to read
    df = df.sort_values(["ticker", "year", "quarter"]).reset_index(drop=True)

    print(f"\n{'─'*40}")
    print(f"Total transcripts loaded : {len(df)}")
    print(f"Total companies          : {df['company'].nunique()}")
    print(
        f"Year range               : {df['year'].min()} → {df['year'].max()}")
    print(f"Files skipped            : {skipped}")

    return df


# ── Step 5: Save to processed folder ──────────────────────────
def save_processed(df: pd.DataFrame) -> None:
    """
    Save the DataFrame to CSV.
    We drop transcript_text when saving the preview
    because 1185 full transcripts in one CSV is huge —
    we'll keep text in memory during processing.
    """
    # Save FULL version including text
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved → {OUTPUT_PATH}")

    # Also save a lightweight metadata-only version (no text)
    # Useful for quickly inspecting the dataset
    meta_path = OUTPUT_PATH.replace("transcripts.csv", "metadata.csv")
    df.drop(columns=["transcript_text"]).to_csv(meta_path, index=False)
    print(f"Saved → {meta_path}  (metadata only, no text)")


# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_all_transcripts()

    print("\n── Sample rows (no text column) ────────────")
    print(df.drop(columns=["transcript_text"]).head(10).to_string())

    print("\n── Companies in dataset ─────────────────────")
    print(sorted(df["company"].unique()))

    save_processed(df)
