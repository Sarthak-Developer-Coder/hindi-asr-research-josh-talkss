#!/usr/bin/env python3
"""
Q2: Hindi Number Normalization + English Word Tagging

Converts Hindi numerals to digits (दो → 2) and tags English words with [EN]...[/EN].
Input: CSV with text column (or manifest from preprocess_dataset.py)
Output: CSV with normalized_text column
"""

import argparse
import csv
import json
import logging
import re
from pathlib import Path
from typing import Optional

# Hindi to English number mapping
HINDI_NUMBERS = {
    'शून्य': '0', 'सुन्न': '0',
    'एक': '1', 'ईक': '1',
    'दो': '2', 'दु': '2',
    'तीन': '3',
    'चार': '4', 'चार': '4',
    'पाँच': '5', 'पांच': '5', 'पंच': '5',
    'छः': '6', 'छ': '6', 'छह': '6',
    'सात': '7',
    'आठ': '8',
    'नौ': '9', 'नव': '9',
    'दस': '10', 'दश': '10',
    'ग्यारह': '11',
    'बारह': '12',
    'तेरह': '13',
    'चौदह': '14',
    'पंद्रह': '15',
    'सोलह': '16',
    'सत्रह': '17',
    'अट्ठारह': '18',
    'उन्नीस': '19',
    'बीस': '20',
    'तीस': '30',
    'चालीस': '40',
    'पचास': '50',
    'साठ': '60',
    'सत्तर': '70',
    'अस्सी': '80',
    'नब्बे': '90',
    'सौ': '100',
    'हजार': '1000',
    'लाख': '100000',
    'करोड़': '10000000',
}

# Common English words for detection (Hinglish context)
COMMON_ENGLISH_WORDS = {
    'hello', 'hi', 'ok', 'okay', 'yes', 'no', 'thank', 'thanks', 'please',
    'good', 'bad', 'best', 'nice', 'great', 'excellent', 'poor', 'okay',
    'sorry', 'welcome', 'bye', 'goodbye', 'hello', 'want', 'need', 'help',
    'name', 'age', 'time', 'day', 'date', 'week', 'month', 'year', 'today',
    'yesterday', 'tomorrow', 'morning', 'evening', 'night', 'afternoon',
    'phone', 'mobile', 'email', 'address', 'number', 'call', 'message',
    'chat', 'reply', 'answer', 'question', 'word', 'letter', 'sentence',
    'book', 'pen', 'paper', 'desk', 'table', 'chair', 'room', 'door',
    'window', 'house', 'school', 'college', 'office', 'hospital', 'bank',
    'shop', 'market', 'street', 'road', 'car', 'bus', 'train', 'station',
    'airport', 'hotel', 'food', 'water', 'tea', 'coffee', 'milk', 'bread',
    'rice', 'dal', 'chicken', 'fish', 'meat', 'vegetable', 'fruit',
    'apple', 'orange', 'banana', 'mango', 'grape', 'melon', 'papaya',
    'family', 'mother', 'father', 'brother', 'sister', 'aunt', 'uncle',
    'friend', 'teacher', 'doctor', 'engineer', 'lawyer', 'student',
    'money', 'dollar', 'rupee', 'penny', 'coin', 'note', 'cheque',
    'play', 'watch', 'read', 'write', 'listen', 'speak', 'hear', 'see',
    'run', 'walk', 'sit', 'stand', 'jump', 'sleep', 'eat', 'work',
    'online', 'internet', 'website', 'email', 'facebook', 'whatsapp',
    'google', 'twitter', 'youtube', 'instagram', 'telegram', 'app',
    'computer', 'laptop', 'tablet', 'screen', 'keyboard', 'mouse',
    'button', 'video', 'music', 'photo', 'image', 'picture', 'film',
    'very', 'little', 'big', 'small', 'long', 'short', 'new', 'old',
    'fast', 'slow', 'hot', 'cold', 'wet', 'dry', 'clean', 'dirty',
    'simple', 'easy', 'hard', 'difficult', 'impossible', 'possible',
    'hello', 'sir', 'madam', 'mr', 'mrs', 'ms', 'dr', 'prof',
}

logger = logging.getLogger(__name__)


def normalize_hindi_numbers(text: str) -> str:
    """Convert Hindi numerals to digits."""
    result = text
    for hindi, digit in HINDI_NUMBERS.items():
        result = re.sub(rf'\b{hindi}\b', digit, result, flags=re.IGNORECASE)
    return result


def tag_english_words(text: str, enable_tagging: bool = True) -> str:
    """Detect and tag English words with [EN]...[/EN]."""
    if not enable_tagging:
        return text
    
    # Split by spaces and non-word chars, preserving delimiters
    words = re.findall(r'\b\w+\b|\W+', text)
    
    result = []
    for item in words:
        # If it's a word (not purely whitespace/punct)
        if re.match(r'\w+', item):
            lower_item = item.lower()
            # Check if it's English word
            if lower_item in COMMON_ENGLISH_WORDS or (
                all(ord(c) < 128 for c in item) and not re.match(r'^\d+$', item)
            ):
                result.append(f"[EN]{item}[/EN]")
            else:
                result.append(item)
        else:
            result.append(item)
    
    return ''.join(result)


def normalize_text(text: str, normalize_numbers: bool = True, tag_english: bool = True) -> str:
    """Full normalization pipeline."""
    if not text:
        return text
    
    text = str(text).strip()
    
    if normalize_numbers:
        text = normalize_hindi_numbers(text)
    
    if tag_english:
        text = tag_english_words(text)
    
    return text


def process_csv(
    input_path: Path,
    output_path: Path,
    text_column: str = "text",
    normalize_numbers: bool = True,
    tag_english: bool = True,
    errors_path: Optional[Path] = None,
) -> tuple[int, int]:
    """Process CSV file, normalizing numbers and tagging English words."""
    
    errors = []
    processed = 0
    skipped = 0
    
    try:
        with open(input_path, 'r', encoding='utf-8-sig') as infile:
            reader = csv.DictReader(infile)
            if not reader.fieldnames:
                logger.error("CSV has no header row")
                return 0, 1
            
            fieldnames = reader.fieldnames + ["normalized_text"]
            
            with open(output_path, 'w', newline='', encoding='utf-8') as outfile:
                writer = csv.DictWriter(outfile, fieldnames=fieldnames)
                writer.writeheader()
                
                for row_idx, row in enumerate(reader, start=2):
                    try:
                        if text_column not in row:
                            errors.append({"row": row_idx, "error": f"Column '{text_column}' not found"})
                            skipped += 1
                            continue
                        
                        text = row.get(text_column, "")
                        normalized = normalize_text(
                            text,
                            normalize_numbers=normalize_numbers,
                            tag_english=tag_english
                        )
                        
                        row["normalized_text"] = normalized
                        writer.writerow(row)
                        processed += 1
                    
                    except Exception as e:
                        errors.append({"row": row_idx, "error": str(e)})
                        skipped += 1
    
    except Exception as e:
        logger.error(f"Failed to read/write CSV: {e}")
        return 0, 1
    
    # Write error log
    if errors_path and errors:
        with open(errors_path, 'w') as f:
            for err in errors:
                f.write(json.dumps(err) + '\n')
    
    return processed, skipped


def main():
    parser = argparse.ArgumentParser(
        description="Q2: Normalize Hindi numbers + tag English words"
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
        help="Output CSV with normalized_text column (default: input_normalized.csv)"
    )
    parser.add_argument(
        "--text-column",
        type=str,
        default="text",
        help="Name of column containing text (default: 'text')"
    )
    parser.add_argument(
        "--no-normalize-numbers",
        action="store_true",
        help="Disable number normalization"
    )
    parser.add_argument(
        "--no-tag-english",
        action="store_true",
        help="Disable English word tagging"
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
    
    output_path = args.output or args.input.parent / f"{args.input.stem}_normalized.csv"
    errors_path = args.errors or args.input.parent / f"{args.input.stem}_normalize_errors.jsonl"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    logger.info(f"Processing {args.input}...")
    processed, skipped = process_csv(
        args.input,
        output_path,
        text_column=args.text_column,
        normalize_numbers=not args.no_normalize_numbers,
        tag_english=not args.no_tag_english,
        errors_path=errors_path if args.errors else None,
    )
    
    logger.info(f"Processed: {processed}, Skipped: {skipped}")
    logger.info(f"Output saved to {output_path}")
    if skipped > 0:
        logger.warning(f"Error log: {errors_path}")


if __name__ == "__main__":
    main()
