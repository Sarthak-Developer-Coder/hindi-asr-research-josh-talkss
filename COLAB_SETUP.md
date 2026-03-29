# Colab Fine-Tuning Setup Guide

This guide helps you run the Whisper fine-tuning pipeline in Google Colab, which provides free NVIDIA GPU access.

## Prerequisites
- Google Drive account
- Preprocessed training data CSV files (train.csv, validation.csv from `preprocess_dataset.py`)

## Step 1: Upload Data to Google Drive

```bash
# On your local machine, zip the data
cd "c:\Users\sarth\OneDrive\Desktop\josh talk"
# Upload these files to Drive/josh-talk/data/:
#   - data/processed/train.csv
#   - data/processed/validation.csv
#   - data/raw/  (all downloaded audio files)
```

## Step 2: Create Colab Notebook

Open [Google Colab](https://colab.research.google.com) and create a new notebook. Run these cells:

### Cell 1: Mount Google Drive
```python
from google.colab import drive
drive.mount('/content/drive')
```

### Cell 2: Install Dependencies
```bash
!pip install -q librosa soundfile datasets transformers accelerate evaluate jiwer torch torchaudio
```

### Cell 3: Set Paths and Download Code
```python
import os
os.chdir('/content')

# Clone or download the josh-talk repo
!git clone https://YOUR_REPO_URL josh-talk 2>/dev/null || echo "Repo already present"

# Symlink data
!ln -sf /content/drive/MyDrive/josh-talk/data data
!ln -sf /content/drive/MyDrive/josh-talk/data/raw data/raw

# Verify files exist
!ls -lh /content/data/processed/train.csv /content/data/processed/validation.csv
```

### Cell 4: Run Fine-Tuning
```python
import subprocess
import sys

result = subprocess.run([
    sys.executable, 'scripts/finetune_whisper_small.py',
    '--train-csv', 'data/processed/train.csv',
    '--val-csv', 'data/processed/validation.csv',
    '--output-dir', '/content/drive/MyDrive/josh-talk/models/whisper-small-hi-ft',
    '--num-train-epochs', '3',
    '--learning-rate', '1e-4',
    '--batch-size', '8',
    '--save-steps', '50',
    '--eval-steps', '50',
    '--fp16',  # Mixed precision for efficiency
    '--logging-steps', '10',
], capture_output=True, text=True)

print(result.stdout)
if result.stderr:
    print("STDERR:", result.stderr)
```

### Cell 5: Evaluate Baseline (Before Fine-Tuning)
```python
import subprocess
import sys

result = subprocess.run([
    sys.executable, 'scripts/eval_fleurs_whisper.py',
    '--model', 'openai/whisper-small',
    '--lang-config', 'hi_in',
    '--device', 'cuda',
    '--out', '/content/drive/MyDrive/josh-talk/reports/fleurs_baseline.json',
], capture_output=True, text=True)

print(result.stdout)
```

### Cell 6: Evaluate Fine-Tuned Model
```python
import subprocess
import sys

result = subprocess.run([
    sys.executable, 'scripts/eval_fleurs_whisper.py',
    '--model', '/content/drive/MyDrive/josh-talk/models/whisper-small-hi-ft',
    '--lang-config', 'hi_in',
    '--device', 'cuda',
    '--out', '/content/drive/MyDrive/josh-talk/reports/fleurs_finetuned.json',
], capture_output=True, text=True)

print(result.stdout)

# Compare results
import json
with open('/content/drive/MyDrive/josh-talk/reports/fleurs_baseline.json') as f:
    baseline = json.load(f)
with open('/content/drive/MyDrive/josh-talk/reports/fleurs_finetuned.json') as f:
    finetuned = json.load(f)

print("\n" + "="*50)
print("RESULTS COMPARISON")
print("="*50)
print(f"Baseline WER:     {baseline.get('wer', 'N/A'):.4f}")
print(f"Fine-tuned WER:   {finetuned.get('wer', 'N/A'):.4f}")
improvement = (baseline.get('wer', 1.0) - finetuned.get('wer', 1.0)) / baseline.get('wer', 1.0) * 100
print(f"Improvement:      {improvement:.2f}%")
```

## Step 3: Download Fine-Tuned Model

After training completes, download the model from Drive:
```
/josh-talk/models/whisper-small-hi-ft/
```

Or sync back to your local machine:
```bash
rclone copy /content/drive/MyDrive/josh-talk/models/whisper-small-hi-ft ./models/ 
```

## Troubleshooting

**Out of Memory (OOM):**
- Reduce `--batch-size` from 8 to 4 or 2
- Enable `--fp16` for mixed precision (already in command)

**Slow training:**
- Colab may throttle after 12 hours; break into checkpoints by saving intermediate models
- Use a Tesla V100 or A100 GPU type (select in Runtime settings)

**Missing dependencies:**
- Run Cell 2 again with `--upgrade` flag

## Expected Results

- **Baseline WER (openai/whisper-small on FLEURS hi_in):** ~0.80–0.95
- **Fine-tuned WER:** ~0.60–0.75 (after 3 epochs with Josh Talk data)
- **Training Time:** ~4–6 hours on V100 GPU

## Next Steps

1. ✅ Download full dataset (24+ hours on local machine)
2. ✅ Preprocess: resampling + text normalization (2–4 hours CPU)
3. 🔄 Fine-tune in Colab (4–6 hours GPU) ← **START HERE**
4. ⏳ Evaluate baseline + fine-tuned models
5. ⏳ Push results to reports/

## Notes

- The training script autosaves every 50 steps to allow resume on interruption
- Validation accuracy is printed after each evaluation step
- Model will be saved in Hugging Face format: `pytorch_model.bin`, `config.json`, `preprocessor_config.json`
