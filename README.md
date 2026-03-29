# Josh Talks — ASR Assignment (Hindi)

Complete pipeline for Q1–Q4 ASR tasks: dataset download, preprocessing, fine-tuning, text normalization, spelling detection, and multi-model WER evaluation.

## Quick Setup

```bash
pip install -r requirements.txt
python scripts/download_dataset.py --input "c:/Downloads/FT Data - data.csv" --out data/processed/manifest_ft_full.csv
python scripts/preprocess_dataset.py --manifest data/processed/manifest_ft_full.csv --out-dir data/processed
```

## Full Workflow (Q1–Q4)

### Q1: Download + Preprocess + Fine-Tune

**Step 1.1: Download** (24–48 hours for ~100 recordings)
```bash
python scripts/download_dataset.py \
  --input "c:/Users/sarth/Downloads/FT Data - data.csv" \
  --out data/processed/manifest_ft_full.csv \
  --workers 8 \
  --errors reports/download_errors_ft_full.jsonl
```

The downloader automatically rewrites legacy URLs:
- Old: `https://storage.googleapis.com/joshtalks-data-collection/hq_data/hi/...`
- New: `https://storage.googleapis.com/upload_goai/...`

**Step 1.2: Preprocess** (2–4 hours CPU)
```bash
python scripts/preprocess_dataset.py \
  --manifest data/processed/manifest_ft_full.csv \
  --out-dir data/processed \
  --target-sr 16000 \
  --seed 42 \
  --train-ratio 0.8 \
  --val-ratio 0.1
```

Outputs:
- `data/processed/train.csv` — Training split
- `data/processed/validation.csv` — Validation split  
- `data/processed/test.csv` — Test split
- `data/processed/dataset_preprocessed.csv` — Full dataset with normalized audio

**Step 1.3: Fine-Tune Whisper** (4–6 hours GPU, recommend Colab)

See [COLAB_SETUP.md](COLAB_SETUP.md) for Google Colab instructions.

Local alternative (requires CUDA + Python 3.10–3.11):
```bash
python scripts/finetune_whisper_small.py \
  --train-csv data/processed/train.csv \
  --val-csv data/processed/validation.csv \
  --output-dir models/whisper-small-hi-ft \
  --num-train-epochs 3 \
  --learning-rate 1e-4 \
  --batch-size 8 \
  --fp16
```

**Step 1.4: Evaluate Baseline**
```bash
python scripts/eval_fleurs_whisper.py \
  --model openai/whisper-small \
  --lang-config hi_in \
  --device cuda \
  --out reports/fleurs_baseline.json
```

**Step 1.5: Evaluate Fine-Tuned Model**
```bash
python scripts/eval_fleurs_whisper.py \
  --model models/whisper-small-hi-ft \
  --lang-config hi_in \
  --device cuda \
  --out reports/fleurs_finetuned.json
```

### Q2: Number Normalization + English Word Tagging

Convert Hindi numerals (दो → 2) and tag English words with [EN]...[/EN]:

```bash
python scripts/normalize_numbers_en_words.py \
  --input data/processed/dataset_preprocessed.csv \
  --output data/processed/dataset_normalized.csv \
  --text-column text
```

Options:
- `--no-normalize-numbers` — Skip number conversion
- `--no-tag-english` — Skip English word tagging
- `--errors reports/normalize_errors.jsonl` — Error details

### Q3: Spelling Error Detection

Detect phonetic and character-level spelling errors in Hindi text:

```bash
python scripts/detect_spelling_errors.py \
  --input data/processed/dataset_preprocessed.csv \
  --output data/processed/dataset_spelling.csv \
  --text-column text \
  --threshold 0.4
```

Outputs `spelling_errors` (count) and `error_details` (JSON with suggestions).

Options:
- `--threshold <0.0-1.0>` — Confidence threshold (lower = more errors detected)

### Q4: Lattice WER Evaluation

Evaluate multi-model outputs using confusion-network consensus:

```bash
python scripts/evaluate_lattice_wer.py \
  --input data/raw/Question\ 4\ -\ Task.csv \
  --out-json reports/lattice_eval_q4.json \
  --models "Model H,Model i,Model m"
```

Expected input columns:
- `segment_url_link` — For reference
- `Human` — Ground truth  
- `Model H`, `Model i`, `Model m`, ... — Model outputs

Output JSON:
```json
{
  "model_wers": {
    "Model H": 0.0,
    "Model i": 0.0037,
    "Model m": 0.1577
  },
  "lattice_consensus_wer": 0.0171,
  "merged_hypothesis": "..."
}
```

## Directory Structure

```
.
├── data/
│   ├── raw/
│   │   ├── audio/*.wav              # Downloaded audio files
│   │   ├── transcriptions/*.json    # Transcription metadata
│   │   └── metadata/*.json          # Additional metadata
│   └── processed/
│       ├── manifest_ft_full.csv     # Full manifest with rewritten URLs
│       ├── train.csv                # Training split
│       ├── validation.csv           # Validation split
│       ├── test.csv                 # Test split
│       ├── dataset_preprocessed.csv # Full normalized dataset
│       ├── dataset_normalized.csv   # After Q2 normalization
│       └── dataset_spelling.csv     # After Q3 spell detection
├── models/
│   └── whisper-small-hi-ft/         # Fine-tuned Whisper checkpoint
├── reports/
│   ├── download_errors_ft_full.jsonl       # Download issues
│   ├── lattice_eval_q4.json         # Q4 lattice WER results
│   ├── fleurs_baseline.json         # Q1 baseline evaluation
│   └── fleurs_finetuned.json        # Q1 fine-tuned evaluation
└── scripts/
    ├── download_dataset.py          # Q1 dataset downloader
    ├── preprocess_dataset.py        # Q1 preprocessor
    ├── finetune_whisper_small.py    # Q1 fine-tuner
    ├── eval_fleurs_whisper.py       # Q1 evaluator
    ├── normalize_numbers_en_words.py# Q2 normalizer
    ├── detect_spelling_errors.py    # Q3 spell detector
    └── evaluate_lattice_wer.py      # Q4 lattice WER
```

## Requirements

Python 3.10–3.11 recommended (Python 3.14 has build issues with tokenizers/sentencepiece).

Key packages:
- `librosa` — Audio processing
- `transformers` — Hugging Face models
- `datasets` — Data loaders
- `accelerate` — Multi-GPU training
- `torch` — Deep learning
- `evaluate` — Metrics (WER, CER)
- `jiwer` — Edit distance alignment

Install all:
```bash
pip install -r requirements.txt
```

## Environment Notes

**Local Python 3.14:** Some HF packages (tokenizers, sentencepiece) lack pre-built wheels. All scripts use lazy imports to allow `--help` without full stack. For compute-intensive tasks (fine-tuning, evaluation), use:
- Google Colab (free GPU) — **Recommended**
- Python 3.10–3.11 locally with CUDA
- Linux with pre-built wheels

See [COLAB_SETUP.md](COLAB_SETUP.md) for Colab instructions.

## URL Rewriting

The downloader automatically converts old bucket URLs to the new `upload_goai` format. If needed, disable with:
```bash
python scripts/download_dataset.py --input dataset.csv --no-rewrite-upload-goai
```

Manual verification:
```python
from scripts.download_dataset import _rewrite_to_upload_goai
old = "https://storage.googleapis.com/joshtalks-data-collection/hq_data/hi/recording_123_wav.wav"
new = _rewrite_to_upload_goai(old)
print(new)  # https://storage.googleapis.com/upload_goai/recording_123_wav.wav
```

## Troubleshooting

**Error: Audio file not found / 404 on download**
- The URL rewrite is automatic; verify with above command
- Check network connectivity to `storage.googleapis.com`

**OOM during preprocessing**
- Reduce `--workers` in downloader (default 8)
- Process in batches with smaller `--max-rows`

**CUDA out of memory during fine-tuning**
- Reduce `--batch-size` to 4 or 2
- Enable `--fp16` for mixed precision
- Use Colab's GPU (free, higher VRAM)

**Missing dependencies**
- Run `pip install -r requirements.txt` again
- Update pip: `pip install --upgrade pip`

## Citation

Josh Talks ASR Task (Q1–Q4)
- Q1: Whisper fine-tuning on Hindi dataset
- Q2: Text normalization (Hindi → digit, English tagging)
- Q3: Spelling error detection (phonetic + morphological)
- Q4: Lattice WER evaluation for multi-model consensus

