#!/usr/bin/env python3
"""
Q3: Spelling Error Detection and Classification

Detects potential spelling errors in Hindi text and assigns confidence scores.
Uses common phonetic patterns, word frequency heuristics, and edit distance.

Input: CSV with text column
Output: CSV with spelling_errors and error_details (JSON) columns
"""

import argparse
import csv
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# Common Hindi diacritics and their variations
HINDI_DIACRITICS = {
    '\u093F': '[i]',  # ि
    '\u0940': '[I]',  # ी
    '\u0941': '[u]',  # ु
    '\u0942': '[U]',  # ू
    '\u0947': '[e]',  # े
    '\u0948': '[E]',  # ै
    '\u094B': '[o]',  # ो
    '\u094C': '[O]',  # ौ
}

# Common single-letter substitution errors (phonetically similar)
PHONETIC_ERRORS = {
    'च': ['छ', 'क'],  # ch-sounds
    'क': ['ख', 'च'],  # k-sounds
    'ट': ['ठ', 'त'],  # hard-t sounds
    'त': ['ध', 'ट'],  # soft-t sounds
    'प': ['फ', 'ब'],  # p-sounds
    'ब': ['भ', 'प'],  # b-sounds
    'श': ['स', 'ष'],  # sh-sounds
    'ज': ['झ', 'य'],  # j-sounds
    'ड': ['ढ', 'द'],  # d-sounds
    'द': ['ध', 'ड'],  # d-sounds
}

# Common spelling patterns (suffix errors, morphology)
COMMON_SUFFIXES = ['ना', 'ही', 'को', 'में', 'पर', 'यो', 'या', 'वा', 'से', 'का', 'को']

# Minimum length for spell-check
MIN_WORD_LENGTH = 3


class SpellingErrorDetector:
    """Detects and classifies spelling errors in Hindi text."""
    
    def __init__(self, enable_phonetic: bool = True, enable_length: bool = True):
        self.enable_phonetic = enable_phonetic
        self.enable_length = enable_length
        self.error_patterns = []
    
    def extract_words(self, text: str):
        """Extract Hindi words from text."""
        # Match sequences of Devanagari characters
        devanagari = r'[\u0900-\u097F]+'
        return re.findall(devanagari, text)
    
    def edit_distance(self, a: str, b: str) -> int:
        """Calculate edit distance between two strings."""
        if len(a) < len(b):
            a, b = b, a
        if len(b) == 0:
            return len(a)
        
        previous_row = range(len(b) + 1)
        for i, char_a in enumerate(a):
            current_row = [i + 1]
            for j, char_b in enumerate(b):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (char_a != char_b)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def phonetic_similarity(self, word: str) -> list[tuple[str, float]]:
        """Find phonetically similar words with error probability."""
        candidates = []
        
        for i, char in enumerate(word):
            if char in PHONETIC_ERRORS:
                for similar_char in PHONETIC_ERRORS[char]:
                    candidate = word[:i] + similar_char + word[i+1:]
                    # Higher confidence for single-char substitutions
                    confidence = 0.7 if len(word) <= 4 else 0.5
                    candidates.append((candidate, confidence))
        
        return candidates[:5]  # Top 5 candidates
    
    def length_anomaly(self, word: str) -> Optional[tuple[str, float]]:
        """Detect repeated or missing characters."""
        if len(word) < MIN_WORD_LENGTH:
            return None
        
        # Check for repetition (like 'हहँ' instead of 'हँ')
        for i in range(len(word) - 1):
            if word[i] == word[i+1]:
                candidate = word[:i] + word[i+1:]
                return (candidate, 0.6)  # Medium confidence
        
        return None
    
    def detect_errors(self, text: str, threshold: float = 0.4) -> dict:
        """Detect all spelling errors in text."""
        words = self.extract_words(text)
        errors = []
        error_count = 0
        
        for word in words:
            if len(word) < MIN_WORD_LENGTH:
                continue
            
            word_errors = []
            
            # Phonetic error detection
            if self.enable_phonetic:
                phonetic_candidates = self.phonetic_similarity(word)
                for candidate, confidence in phonetic_candidates:
                    if confidence >= threshold:
                        word_errors.append({
                            'original': word,
                            'suggestion': candidate,
                            'error_type': 'phonetic_substitution',
                            'confidence': round(confidence, 2)
                        })
                        error_count += 1
            
            # Length anomaly detection
            if self.enable_length:
                length_error = self.length_anomaly(word)
                if length_error:
                    candidate, confidence = length_error
                    if confidence >= threshold:
                        word_errors.append({
                            'original': word,
                            'suggestion': candidate,
                            'error_type': 'character_repetition',
                            'confidence': round(confidence, 2)
                        })
                        error_count += 1
            
            errors.extend(word_errors)
        
        return {
            'text': text,
            'total_words': len(words),
            'error_count': error_count,
            'errors': errors[:20],  # Top 20 errors
        }


def process_csv(
    input_path: Path,
    output_path: Path,
    text_column: str = "text",
    error_threshold: float = 0.4,
    errors_path: Optional[Path] = None,
) -> tuple[int, int]:
    """Process CSV for spelling errors."""
    
    detector = SpellingErrorDetector(enable_phonetic=True, enable_length=True)
    errors_log = []
    processed = 0
    skipped = 0
    
    try:
        with open(input_path, 'r', encoding='utf-8-sig') as infile:
            reader = csv.DictReader(infile)
            if not reader.fieldnames:
                logger.error("CSV has no header row")
                return 0, 1
            
            fieldnames = reader.fieldnames + ["spelling_errors", "error_details"]
            
            with open(output_path, 'w', newline='', encoding='utf-8') as outfile:
                writer = csv.DictWriter(outfile, fieldnames=fieldnames)
                writer.writeheader()
                
                for row_idx, row in enumerate(reader, start=2):
                    try:
                        if text_column not in row:
                            errors_log.append({"row": row_idx, "error": f"Column '{text_column}' not found"})
                            skipped += 1
                            continue
                        
                        text = row.get(text_column, "")
                        detection_result = detector.detect_errors(text, threshold=error_threshold)
                        
                        row["spelling_errors"] = detection_result['error_count']
                        row["error_details"] = json.dumps(detection_result, ensure_ascii=False)
                        
                        writer.writerow(row)
                        processed += 1
                    
                    except Exception as e:
                        errors_log.append({"row": row_idx, "error": str(e)})
                        skipped += 1
    
    except Exception as e:
        logger.error(f"Failed to read/write CSV: {e}")
        return 0, 1
    
    # Write error log
    if errors_path and errors_log:
        with open(errors_path, 'w') as f:
            for err in errors_log:
                f.write(json.dumps(err) + '\n')
    
    return processed, skipped


def main():
    parser = argparse.ArgumentParser(
        description="Q3: Detect spelling errors in Hindi text"
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input CSV (from preprocess_dataset.py or raw data)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV with spelling_errors column (default: input_spelling.csv)"
    )
    parser.add_argument(
        "--text-column",
        type=str,
        default="text",
        help="Name of column containing text (default: 'text')"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Error confidence threshold (0.0-1.0, default: 0.4)"
    )
    parser.add_argument(
        "--errors",
        type=Path,
        default=None,
        help="Path to write error log (JSONL)"
    )
    
    args = parser.parse_args()
    
    if not args.input.exists():
        logger.error(f"Input file not found: {args.input}")
        return 1
    
    output_path = args.output or args.input.parent / f"{args.input.stem}_spelling.csv"
    errors_path = args.errors or args.input.parent / f"{args.input.stem}_spelling_errors.jsonl"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    logger.info(f"Processing {args.input}...")
    processed, skipped = process_csv(
        args.input,
        output_path,
        text_column=args.text_column,
        error_threshold=args.threshold,
        errors_path=errors_path,
    )
    
    logger.info(f"Processed: {processed}, Skipped: {skipped}")
    logger.info(f"Output saved to {output_path}")
    if skipped > 0:
        logger.warning(f"Error log: {errors_path}")


if __name__ == "__main__":
    main()
