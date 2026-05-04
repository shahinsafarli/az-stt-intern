"""
finetune.py — Fine-tune Whisper-small on Common Voice Azerbaijani.

Strategy
--------
* Use `openai/whisper-small` (tiny enough to train on free Colab T4)
* Fine-tune on a 200-sample training subset
* Validate on 50 samples every epoch
* Track WER and loss; save the best checkpoint
* Produce training-curve plots at the end

Usage
-----
    # On Colab (recommended):
    !python part_b/finetune.py

    # Locally (needs CUDA GPU ≥ 8 GB VRAM):
    python part_b/finetune.py

Outputs
-------
    results/part_b_metrics.json       — pre/post WER comparison
    results/part_b_training_curve.png — loss + WER per epoch
    results/part_b_comparison.csv     — per-sample comparison table
    models/whisper-small-az/          — best checkpoint
"""

import json
import os
import csv
import torch
import numpy as np
import evaluate as hf_evaluate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from datasets import load_dataset, Audio, DatasetDict
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
)
from jiwer import wer as compute_wer, cer as compute_cer

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "part_a"))
from dataset import clean_text

# ── Configuration ─────────────────────────────────────────────────────────────

BASE_MODEL_ID    = "openai/whisper-small"
LANGUAGE         = "azerbaijani"
LANGUAGE_CODE    = "az"
TASK             = "transcribe"

TRAIN_SAMPLES    = 200
EVAL_SAMPLES     = 50
TEST_SAMPLES     = 100

NUM_EPOCHS       = 10
BATCH_SIZE       = 8
GRAD_ACCUM_STEPS = 2          # effective batch = 8 × 2 = 16
LEARNING_RATE    = 1e-5
WARMUP_STEPS     = 50
SAVE_STEPS       = 100
EVAL_STEPS       = 50
MAX_INPUT_LENGTH = 30          # seconds
PATIENCE         = 3           # early stopping

MODEL_OUTPUT_DIR = Path("models/whisper-small-az")
RESULTS_DIR      = Path("results")

# ── Data collator ─────────────────────────────────────────────────────────────

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]):
        # Input features (mel spectrograms) are already fixed-size — just stack
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # Labels: pad to longest sequence in batch
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch   = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Replace padding token id with -100 (ignored by CrossEntropy)
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Strip BOS token added by the tokenizer if it is the first token
        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


# ── Preprocessing ─────────────────────────────────────────────────────────────

def prepare_dataset(batch, feature_extractor, tokenizer):
    audio = batch["audio"]

    # Compute log-mel spectrogram
    batch["input_features"] = feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]

    # Encode the reference text
    batch["labels"] = tokenizer(batch["sentence"]).input_ids
    return batch


def is_too_long(batch):
    """Filter clips longer than MAX_INPUT_LENGTH seconds."""
    return len(batch["audio"]["array"]) / 16_000 <= MAX_INPUT_LENGTH


# ── Metric ────────────────────────────────────────────────────────────────────

def build_compute_metrics(processor):
    metric = hf_evaluate.load("wer")

    def compute_metrics(pred):
        pred_ids   = pred.predictions
        label_ids  = pred.label_ids

        # Replace -100 back to pad_token_id
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str  = processor.tokenizer.batch_decode(pred_ids,   skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids,  skip_special_tokens=True)

        pred_str  = [clean_text(s) for s in pred_str]
        label_str = [clean_text(s) for s in label_str]

        wer_score = 100 * metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer_score}

    return compute_metrics


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_training_curve(log_history: List[Dict], output_path: Path):
    train_loss, eval_loss, eval_wer, epochs = [], [], [], []

    for entry in log_history:
        if "loss" in entry and "epoch" in entry:
            train_loss.append(entry["loss"])
        if "eval_loss" in entry and "eval_wer" in entry:
            eval_loss.append(entry["eval_loss"])
            eval_wer.append(entry["eval_wer"])
            epochs.append(entry["epoch"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Fine-Tuning: Whisper-small on Common Voice Azerbaijani", fontsize=13)

    # Loss plot
    ax1.plot(epochs, eval_loss, "o-", color="steelblue", label="Eval Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Validation Loss per Epoch")
    ax1.legend()
    ax1.grid(True, alpha=0.4)

    # WER plot
    ax2.plot(epochs, eval_wer, "s-", color="tomato", label="Eval WER (%)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("WER (%)")
    ax2.set_title("Validation WER per Epoch")
    ax2.legend()
    ax2.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"[plot] Saved training curve → {output_path}")


# ── Comparison: base vs fine-tuned ────────────────────────────────────────────

def compare_models(ds_test, base_model, ft_model, processor, device):
    results = []
    ft_model.eval()
    base_model.eval()

    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=LANGUAGE, task=TASK
    )

    for sample in ds_test:
        audio_array = sample["audio"]["array"]
        reference   = clean_text(sample["sentence"])

        inputs = processor(
            audio_array, sampling_rate=16_000, return_tensors="pt"
        ).input_features.to(device)

        with torch.no_grad():
            base_ids = base_model.generate(inputs, forced_decoder_ids=forced_decoder_ids)
            ft_ids   = ft_model.generate(inputs,  forced_decoder_ids=forced_decoder_ids)

        base_hyp = clean_text(processor.decode(base_ids[0], skip_special_tokens=True))
        ft_hyp   = clean_text(processor.decode(ft_ids[0],   skip_special_tokens=True))

        results.append({
            "reference"     : reference,
            "base_hypothesis": base_hyp,
            "ft_hypothesis"  : ft_hyp,
            "base_wer"      : compute_wer(reference, base_hyp),
            "ft_wer"        : compute_wer(reference, ft_hyp),
            "base_cer"      : compute_cer(reference, base_hyp),
            "ft_cer"        : compute_cer(reference, ft_hyp),
        })

    return results


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[finetune] Using device: {device}")

    # ── Processor ─────────────────────────────────────────────────────────────
    feature_extractor = WhisperFeatureExtractor.from_pretrained(BASE_MODEL_ID)
    tokenizer = WhisperTokenizer.from_pretrained(
        BASE_MODEL_ID, language=LANGUAGE, task=TASK
    )
    processor = WhisperProcessor.from_pretrained(
        BASE_MODEL_ID, language=LANGUAGE, task=TASK
    )

    # ── Data ──────────────────────────────────────────────────────────────────
    print("[finetune] Loading dataset ...")
    raw = DatasetDict()
    for split, n in [("train", TRAIN_SAMPLES), ("validation", EVAL_SAMPLES), ("test", TEST_SAMPLES)]:
        ds = load_dataset(
            "mozilla-foundation/common_voice_17_0", "az",
            split=split, trust_remote_code=True
        )
        ds = ds.select_columns(["audio", "sentence"])
        ds = ds.cast_column("audio", Audio(sampling_rate=16_000))
        ds = ds.filter(is_too_long)
        ds = ds.select(range(min(n, len(ds))))
        raw[split] = ds

    print("[finetune] Preprocessing ...")
    prep_fn = lambda b: prepare_dataset(b, feature_extractor, tokenizer)
    ds_processed = raw.map(
        prep_fn,
        remove_columns=raw["train"].column_names,
        num_proc=1,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    print(f"[finetune] Loading base model: {BASE_MODEL_ID} ...")
    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL_ID)
    model.generation_config.language = LANGUAGE_CODE
    model.generation_config.task     = TASK
    model.generation_config.forced_decoder_ids = None

    # ── Collator & metrics ────────────────────────────────────────────────────
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )
    compute_metrics = build_compute_metrics(processor)

    # ── Training args ─────────────────────────────────────────────────────────
    training_args = Seq2SeqTrainingArguments(
        output_dir                  = str(MODEL_OUTPUT_DIR),
        per_device_train_batch_size = BATCH_SIZE,
        gradient_accumulation_steps = GRAD_ACCUM_STEPS,
        learning_rate               = LEARNING_RATE,
        warmup_steps                = WARMUP_STEPS,
        num_train_epochs            = NUM_EPOCHS,
        gradient_checkpointing      = True,
        fp16                        = torch.cuda.is_available(),
        evaluation_strategy         = "steps",
        per_device_eval_batch_size  = BATCH_SIZE,
        predict_with_generate       = True,
        generation_max_length       = 225,
        save_steps                  = SAVE_STEPS,
        eval_steps                  = EVAL_STEPS,
        logging_steps               = 25,
        report_to                   = ["none"],
        load_best_model_at_end      = True,
        metric_for_best_model       = "wer",
        greater_is_better           = False,
        push_to_hub                 = False,
    )

    trainer = Seq2SeqTrainer(
        args            = training_args,
        model           = model,
        train_dataset   = ds_processed["train"],
        eval_dataset    = ds_processed["validation"],
        data_collator   = data_collator,
        compute_metrics = compute_metrics,
        tokenizer       = processor.feature_extractor,
        callbacks       = [EarlyStoppingCallback(early_stopping_patience=PATIENCE)],
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    print("[finetune] Starting training ...")
    trainer.train()

    # ── Save best checkpoint ──────────────────────────────────────────────────
    trainer.save_model(str(MODEL_OUTPUT_DIR))
    processor.save_pretrained(str(MODEL_OUTPUT_DIR))
    print(f"[finetune] Best model saved → {MODEL_OUTPUT_DIR}/")

    # ── Training curves ───────────────────────────────────────────────────────
    plot_training_curve(
        trainer.state.log_history,
        RESULTS_DIR / "part_b_training_curve.png",
    )

    # ── Load base model for comparison ────────────────────────────────────────
    print("[finetune] Loading base model for comparison ...")
    base_model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL_ID).to(device)
    ft_model   = WhisperForConditionalGeneration.from_pretrained(str(MODEL_OUTPUT_DIR)).to(device)

    ds_test_raw = raw["test"]
    print("[finetune] Comparing base vs fine-tuned on test set ...")
    comparison = compare_models(ds_test_raw, base_model, ft_model, processor, device)

    base_avg_wer = float(np.mean([r["base_wer"] for r in comparison]))
    ft_avg_wer   = float(np.mean([r["ft_wer"]   for r in comparison]))
    base_avg_cer = float(np.mean([r["base_cer"] for r in comparison]))
    ft_avg_cer   = float(np.mean([r["ft_cer"]   for r in comparison]))

    print("\n" + "=" * 60)
    print(f"  Base model  — WER: {base_avg_wer*100:.2f}%  CER: {base_avg_cer*100:.2f}%")
    print(f"  Fine-tuned  — WER: {ft_avg_wer*100:.2f}%  CER: {ft_avg_cer*100:.2f}%")
    print(f"  Δ WER improvement: {(base_avg_wer - ft_avg_wer)*100:+.2f}pp")
    print("=" * 60)

    # ── Save comparison results ───────────────────────────────────────────────
    metrics = {
        "base_model"  : BASE_MODEL_ID,
        "ft_model"    : str(MODEL_OUTPUT_DIR),
        "test_samples": len(comparison),
        "base_wer_pct": round(base_avg_wer * 100, 4),
        "ft_wer_pct"  : round(ft_avg_wer   * 100, 4),
        "base_cer_pct": round(base_avg_cer  * 100, 4),
        "ft_cer_pct"  : round(ft_avg_cer    * 100, 4),
        "wer_improvement_pp": round((base_avg_wer - ft_avg_wer) * 100, 4),
    }
    (RESULTS_DIR / "part_b_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2)
    )

    with open(RESULTS_DIR / "part_b_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison[0].keys()))
        writer.writeheader()
        writer.writerows(comparison)

    print(f"[finetune] All results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
