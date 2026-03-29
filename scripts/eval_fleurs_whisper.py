from __future__ import annotations

import argparse
import importlib
import json
import re
from pathlib import Path
from typing import List

import torch
from tqdm import tqdm


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = text.replace("।", " ")
    text = re.sub(r"[\.,!?;:\"'`~\-\(\)\[\]{}<>_/\\]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _edit_distance_words(ref_words: List[str], hyp_words: List[str]) -> int:
    m, n = len(ref_words), len(hyp_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[m][n]


def corpus_wer(references: List[str], hypotheses: List[str]) -> float:
    total_words = 0
    total_edits = 0
    for ref, hyp in zip(references, hypotheses):
        ref_words = ref.split()
        hyp_words = hyp.split()
        total_words += len(ref_words)
        total_edits += _edit_distance_words(ref_words, hyp_words)
    if total_words == 0:
        return 0.0
    return float(total_edits / total_words)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Whisper model on Hindi FLEURS test set")
    p.add_argument("--model", type=str, default="openai/whisper-small")
    p.add_argument("--lang-config", type=str, default="hi_in")
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--device", type=int, default=-1, help="-1 for CPU, >=0 for CUDA device id")
    p.add_argument("--out", type=Path, default=Path("reports/fleurs_eval.json"))
    args = p.parse_args()

    try:
        datasets_mod = importlib.import_module("datasets")
        transformers_mod = importlib.import_module("transformers")
        load_dataset = getattr(datasets_mod, "load_dataset")
        WhisperForConditionalGeneration = getattr(transformers_mod, "WhisperForConditionalGeneration")
        WhisperProcessor = getattr(transformers_mod, "WhisperProcessor")
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "Missing HF dependencies for evaluation. Use Python 3.10/3.11 and install transformers/datasets/evaluate."
        ) from e

    ds = load_dataset("google/fleurs", args.lang_config, split=args.split, trust_remote_code=True)
    if args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model)

    if args.device >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.device}")
    else:
        device = torch.device("cpu")
    model.to(device)
    model.eval()

    references: List[str] = []
    hypotheses: List[str] = []

    for row in tqdm(ds, desc="FLEURS eval"):
        audio = row["audio"]
        inputs = processor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(device)
        with torch.no_grad():
            generated_ids = model.generate(
                input_features,
                language="hindi",
                task="transcribe",
            )
        hyp_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        hyp = normalize_text(hyp_text)
        ref = normalize_text(str(row.get("transcription", "")))

        hypotheses.append(hyp)
        references.append(ref)

    wer_value = corpus_wer(references=references, hypotheses=hypotheses)

    report = {
        "model": args.model,
        "dataset": "google/fleurs",
        "lang_config": args.lang_config,
        "split": args.split,
        "n_samples": len(references),
        "wer": float(wer_value),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
