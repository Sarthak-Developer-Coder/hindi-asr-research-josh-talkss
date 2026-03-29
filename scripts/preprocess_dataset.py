from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import librosa
import soundfile as sf
from tqdm import tqdm


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def extract_text_from_transcription_json(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))

    if isinstance(payload, str):
        return payload.strip()
    if isinstance(payload, dict):
        if isinstance(payload.get("text"), str):
            return payload["text"].strip()
        if isinstance(payload.get("transcript"), str):
            return payload["transcript"].strip()
        if isinstance(payload.get("segments"), list):
            parts = [str(x.get("text", "")).strip() for x in payload["segments"] if isinstance(x, dict)]
            return " ".join([p for p in parts if p]).strip()
    if isinstance(payload, list):
        parts = []
        for item in payload:
            if isinstance(item, dict):
                text = str(item.get("text", "")).strip()
                if text:
                    parts.append(text)
        return " ".join(parts).strip()

    return ""


def load_and_resample(input_wav: Path, target_sr: int) -> Tuple[List[float], int]:
    y, _ = librosa.load(str(input_wav), sr=target_sr, mono=True)
    return y.tolist(), target_sr


def split_users(user_ids: Iterable[str], seed: int, train_ratio: float, val_ratio: float) -> Dict[str, str]:
    users = sorted(set(u for u in user_ids if u))
    rng = random.Random(seed)
    rng.shuffle(users)

    n = len(users)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_users = set(users[:n_train])
    val_users = set(users[n_train : n_train + n_val])

    out = {}
    for u in users:
        if u in train_users:
            out[u] = "train"
        elif u in val_users:
            out[u] = "validation"
        else:
            out[u] = "test"
    return out


def write_csv(path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Preprocess downloaded dataset for Whisper fine-tuning")
    p.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--target-sr", type=int, default=16000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--min-text-len", type=int, default=1)
    args = p.parse_args()

    rows = read_manifest(args.manifest)
    if not rows:
        raise ValueError("Manifest is empty")

    audio_dir = args.out_dir / "audio_16k"
    audio_dir.mkdir(parents=True, exist_ok=True)

    user_to_split = split_users((r.get("user_id", "") for r in rows), args.seed, args.train_ratio, args.val_ratio)

    processed_rows: List[Dict[str, str]] = []
    errors: List[Dict[str, str]] = []

    for r in tqdm(rows, desc="Preprocess"):
        recording_id = (r.get("recording_id") or "").strip()
        user_id = (r.get("user_id") or "").strip()
        audio_path = (r.get("audio_path") or "").strip()
        tr_path = (r.get("transcription_path") or "").strip()

        if not recording_id or not audio_path or not tr_path:
            errors.append({"recording_id": recording_id, "error": "missing required manifest fields"})
            continue

        input_audio = Path(audio_path)
        input_transcription = Path(tr_path)

        try:
            text = extract_text_from_transcription_json(input_transcription)
            text = " ".join(text.split()).strip()
            if len(text) < args.min_text_len:
                errors.append({"recording_id": recording_id, "error": "empty/too-short transcript"})
                continue

            y, sr = load_and_resample(input_audio, args.target_sr)
            out_audio = audio_dir / f"{recording_id}.wav"
            sf.write(str(out_audio), y, sr)

            duration_s = len(y) / float(sr)
            split = user_to_split.get(user_id, "train")

            processed_rows.append(
                {
                    "recording_id": recording_id,
                    "user_id": user_id,
                    "split": split,
                    "audio": str(out_audio.as_posix()),
                    "text": text,
                    "duration_s": f"{duration_s:.3f}",
                }
            )
        except Exception as e:  # noqa: BLE001
            errors.append({"recording_id": recording_id, "error": repr(e)})

    if not processed_rows:
        raise ValueError("No rows were preprocessed successfully")

    processed_rows.sort(key=lambda x: x["recording_id"])
    fieldnames = ["recording_id", "user_id", "split", "audio", "text", "duration_s"]

    full_csv = args.out_dir / "dataset_preprocessed.csv"
    write_csv(full_csv, processed_rows, fieldnames)

    for split in ["train", "validation", "test"]:
        split_rows = [r for r in processed_rows if r["split"] == split]
        write_csv(args.out_dir / f"{split}.csv", split_rows, fieldnames)

    errors_path = Path("reports/preprocess_errors.jsonl")
    errors_path.parent.mkdir(parents=True, exist_ok=True)
    with errors_path.open("w", encoding="utf-8") as f:
        for e in errors:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    print(f"Preprocessed rows: {len(processed_rows)}")
    print(f"Errors: {len(errors)} (see {errors_path})")
    print(f"Wrote: {full_csv}")
    print(f"Wrote splits to directory: {args.out_dir}")


if __name__ == "__main__":
    main()
