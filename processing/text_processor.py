# text_processor.py
# Cleans and structures earnings call documents
# Each file has two parts: a written summary + a real transcript

import re

# Words to protect from our camelCase splitter
PROTECTED_WORDS = {
    'iPhone': 'IPHONE_PROTECTED',
    'iPad': 'IPAD_PROTECTED',
    'iPod': 'IPOD_PROTECTED',
    'iOS': 'IOS_PROTECTED',
    'macOS': 'MACOS_PROTECTED',
    'MacBook': 'MACBOOK_PROTECTED',
    'AirPods': 'AIRPODS_PROTECTED',
    'OpenAI': 'OPENAI_PROTECTED',
    'ChatGPT': 'CHATGPT_PROTECTED',
    'eCommerce': 'ECOMMERCE_PROTECTED',
}


def _protect_words(text):
    """Temporarily replace camelCase brand names so we don't break them."""
    for word, placeholder in PROTECTED_WORDS.items():
        text = text.replace(word, placeholder)
    return text


def _restore_words(text):
    """Restore brand names after processing."""
    for word, placeholder in PROTECTED_WORDS.items():
        text = text.replace(placeholder, word)
    return text


def split_summary_and_transcript(raw_text: str) -> dict:
    """
    Splits the file into its two main parts:
      - 'summary'    : the written analyst summary at the top
      - 'transcript' : the real earnings call dialogue at the bottom

    Why split them? They contain different signals:
      - Summary = analyst interpretation (useful for topic detection)
      - Transcript = raw management speech under pressure (useful for tone/sentiment)

    The boundary between them is always the word 'Operator' 
    preceded by junk metadata.
    """

    operator_pos = raw_text.find('Operator')

    if operator_pos == -1:
        # No transcript found — return whole thing as summary
        return {'summary': raw_text, 'transcript': ''}

    summary = raw_text[:operator_pos]
    transcript = raw_text[operator_pos:]

    # Clean junk from end of summary (the metadata index block)
    # e.g. "Earnings Call Transcript2024-Q1Guidance3...from\n\t\t\t0"
    junk_start = re.search(r'Earnings Call Transcript', summary)
    if junk_start:
        summary = summary[:junk_start.start()]

    return {
        'summary': summary.strip(),
        'transcript': transcript.strip()
    }


def extract_speaker_turns(transcript_text: str) -> dict:
    """
    Extracts management speech from the transcript.

    The original approach tried to detect speaker names, but every company
    formats them differently. Instead, we use a simpler universal strategy:

    1. Split the transcript into paragraphs
    2. Skip paragraphs that look like analyst questions or operator lines
    3. Keep everything else as management speech

    This works across all 50 companies without needing to know their
    exact speaker label format.
    """

    management_text = []
    analyst_text = []

    # Split into paragraphs — each speaker turn is usually a paragraph
    paragraphs = re.split(r'\n{2,}|\r\n{2,}', transcript_text)

    # If no paragraph breaks, split by sentences ending with question marks
    # This handles files that are one big block of text
    if len(paragraphs) <= 3:
        paragraphs = re.split(r'(?<=[.!?])\s{2,}', transcript_text)

    for para in paragraphs:
        para = para.strip()

        if len(para.split()) < 5:
            # Too short to be meaningful speech
            continue

        # Skip operator lines — they're just call logistics
        if para.startswith('Operator') or para.startswith('operator'):
            continue

        # Detect analyst questions:
        # Analysts ask short questions, often ending in '?'
        # or starting with "Thank you", "Hi", "Good morning/afternoon"
        question_starters = [
            'thank you', 'thanks', 'hi,', 'hello,',
            'good morning', 'good afternoon', 'good evening',
            'congratulations', 'great quarter', 'nice quarter'
        ]

        para_lower = para.lower()
        starts_like_question = any(
            para_lower.startswith(s) for s in question_starters)
        ends_with_question = para.rstrip().endswith('?')
        is_short = len(para.split()) < 30

        if ends_with_question and (starts_like_question or is_short):
            analyst_text.append(para)
        else:
            management_text.append(para)

    return {
        'management': ' '.join(management_text),
        'analysts': ' '.join(analyst_text)
    }


def clean_text(text: str) -> str:
    """
    Cleans a block of text for NLP analysis.
    Works on either the summary or transcript section.
    """

    # Protect brand names first
    text = _protect_words(text)

    # Add sentence boundaries at camelCase joins
    # e.g. "GrowthThis quarter" → "Growth. This quarter"
    text = re.sub(r'([a-z])([A-Z][a-z])', r'\1. \2', text)

    # Restore brand names
    text = _restore_words(text)

    # Remove metadata tokens like "Guidance3", "Revenue35"
    text = re.sub(r'\b[A-Z][a-z]+\d+\b', '', text)
    text = re.sub(r'\b\d{4}-Q\d\b', '', text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()

    return text


def chunk_into_sentences(text: str) -> list:
    """
    Splits text into individual sentences for FinBERT analysis.
    FinBERT has a token limit, so we analyze sentence by sentence
    then average the scores in Phase 4.
    """

    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    sentences = [s.strip() for s in sentences if len(s.split()) >= 5]

    return sentences


def process_file(filepath: str) -> dict:
    """
    Master function — runs the full pipeline on one transcript file.
    Call this in Phase 4 instead of calling each function separately.

    Returns a dict with everything we need for analysis.
    """

    with open(filepath, 'r', encoding='utf-8') as f:
        raw_text = f.read()

    # Step 1: Split into summary vs transcript
    parts = split_summary_and_transcript(raw_text)

    # Step 2: Extract speaker turns from transcript
    speakers = extract_speaker_turns(parts['transcript'])

    # Step 3: Clean each section
    cleaned_summary = clean_text(parts['summary'])
    cleaned_management = clean_text(speakers['management'])
    cleaned_analysts = clean_text(speakers['analysts'])

    # Step 4: Chunk into sentences
    summary_sentences = chunk_into_sentences(cleaned_summary)
    management_sentences = chunk_into_sentences(cleaned_management)

    return {
        'summary_text': cleaned_summary,
        'management_text': cleaned_management,
        'analyst_text': cleaned_analysts,
        'summary_sentences': summary_sentences,
        'management_sentences': management_sentences,
    }
