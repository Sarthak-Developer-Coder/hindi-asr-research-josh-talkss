from __future__ import annotations

import argparse
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

import librosa


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], Any]]]) -> Dict[str, Any]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def prepare_dataset(batch: Dict[str, Any], feature_extractor: Any, tokenizer: Any) -> Dict[str, Any]:
    audio_field = batch["audio"]
    if isinstance(audio_field, dict) and "array" in audio_field:
        audio = audio_field
    elif isinstance(audio_field, str):
        # Read audio from preprocessed CSV path and ensure 16k mono.
        arr, sr = librosa.load(audio_field, sr=16000, mono=True)
        audio = {"array": arr, "sampling_rate": sr}
    else:
        raise ValueError(f"Unsupported audio field type: {type(audio_field)}")

    batch["input_features"] = feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]
    batch["labels"] = tokenizer(batch["text"], truncation=True, max_length=448).input_ids
    return batch


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune whisper-small on preprocessed Hindi dataset")
    p.add_argument("--train-csv", type=Path, default=Path("data/processed/train.csv"))
    p.add_argument("--val-csv", type=Path, default=Path("data/processed/validation.csv"))
    p.add_argument("--model", type=str, default="openai/whisper-small")
    p.add_argument("--output-dir", type=Path, default=Path("models/whisper-small-hi-ft"))
    p.add_argument("--num-train-epochs", type=float, default=3.0)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--per-device-train-batch-size", type=int, default=4)
    p.add_argument("--per-device-eval-batch-size", type=int, default=4)
    p.add_argument("--gradient-accumulation-steps", type=int, default=2)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--logging-steps", type=int, default=25)
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--fp16", action="store_true")
    args = p.parse_args()

    try:
        datasets_mod = importlib.import_module("datasets")
        transformers_mod = importlib.import_module("transformers")

        DatasetDict = getattr(datasets_mod, "DatasetDict")
        load_dataset = getattr(datasets_mod, "load_dataset")

        Seq2SeqTrainer = getattr(transformers_mod, "Seq2SeqTrainer")
        Seq2SeqTrainingArguments = getattr(transformers_mod, "Seq2SeqTrainingArguments")
        WhisperForConditionalGeneration = getattr(transformers_mod, "WhisperForConditionalGeneration")
        WhisperProcessor = getattr(transformers_mod, "WhisperProcessor")
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "Missing HF dependencies for fine-tuning. Use Python 3.10/3.11 and install transformers/datasets/accelerate."
        ) from e

    data_files = {
        "train": str(args.train_csv),
        "validation": str(args.val_csv),
    }
    ds = load_dataset("csv", data_files=data_files)
    ds = DatasetDict(ds)

    processor = WhisperProcessor.from_pretrained(args.model, language="Hindi", task="transcribe")
    feature_extractor = processor.feature_extractor
    tokenizer = processor.tokenizer

    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="hindi", task="transcribe")
    model.generation_config.suppress_tokens = []

    ds = ds.map(
        lambda batch: prepare_dataset(batch, feature_extractor, tokenizer),
        remove_columns=ds["train"].column_names,
        num_proc=1,
    )

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.num_train_epochs,
        do_train=True,
        do_eval=True,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        predict_with_generate=True,
        generation_max_length=225,
        fp16=args.fp16,
        save_total_limit=2,
        report_to=["none"],
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=data_collator,
        processing_class=processor,
    )

    trainer.train()
    trainer.save_model(str(args.output_dir))
    processor.save_pretrained(str(args.output_dir))

    print(f"Saved fine-tuned model to: {args.output_dir}")


if __name__ == "__main__":
    main()
