"""
inference.py — ASR inference + WER/CER evaluation on Common Voice Azerbaijani.

Usage
-----
    python part_a/inference.py

Outputs
-------
    results/part_a_metrics.json   — aggregate WER / CER
    results/part_a_examples.json  — best / worst 5 samples
    results/part_a_results.csv    — per-sample predictions
    Console summary table
"""

import json
import os
import csv
import torch
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List

from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
)
from jiwer import wer, cer

from dataset import load_common_voice_az, clean_text

# ── Configuration ─────────────────────────────────────────────────────────────

MODEL_ID    = "openai/whisper-large-v3"   # best multilingual Whisper checkpoint
LANGUAGE    = "azerbaijani"
TASK        = "transcribe"
BATCH_SIZE  = 8
NUM_SAMPLES = None                         # None → full test split
RESULTS_DIR = Path("results")

# ── Helpers ───────────────────────────────────────────────────────────────────

@dataclass
class Sample:
    index: int
    reference: str
    hypothesis: str
    wer: float
    cer: float


def transcribe_batch(
    audio_arrays: List[np.ndarray],
    processor: WhisperProcessor,
    model: WhisperForConditionalGeneration,
    device: torch.device,
) -> List[str]:
    """Run Whisper inference on a list of 16-kHz audio arrays."""
    inputs = processor(
        audio_arrays,
        sampling_rate=16_000,
        return_tensors="pt",
        padding=True,
    ).input_features.to(device)

    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=LANGUAGE, task=TASK
    )

    with torch.no_grad():
        predicted_ids = model.generate(
            inputs,
            forced_decoder_ids=forced_decoder_ids,
        )

    return processor.batch_decode(predicted_ids, skip_special_tokens=True)


def evaluate(samples: List[Sample]):
    refs  = [s.reference   for s in samples]
    hyps  = [s.hypothesis  for s in samples]
    avg_wer = float(np.mean([s.wer for s in samples]))
    avg_cer = float(np.mean([s.cer for s in samples]))
    return avg_wer, avg_cer, refs, hyps


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[inference] Using device: {device}")

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"[inference] Loading processor and model: {MODEL_ID} ...")
    processor = WhisperProcessor.from_pretrained(MODEL_ID)
    model     = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
    model.to(device).eval()

    # ── Load dataset ──────────────────────────────────────────────────────────
    ds = load_common_voice_az(split="test", num_samples=NUM_SAMPLES)

    # ── Inference loop ────────────────────────────────────────────────────────
    all_samples: List[Sample] = []
    indices     = list(range(len(ds)))

    for batch_start in range(0, len(indices), BATCH_SIZE):
        batch_indices = indices[batch_start : batch_start + BATCH_SIZE]
        batch         = ds.select(batch_indices)

        audio_arrays = [x["audio"]["array"] for x in batch]
        references   = [clean_text(x["sentence"]) for x in batch]

        hypotheses = transcribe_batch(audio_arrays, processor, model, device)
        hypotheses = [clean_text(h) for h in hypotheses]

        for i, (ref, hyp) in enumerate(zip(references, hypotheses)):
            sample_wer = wer(ref, hyp)
            sample_cer = cer(ref, hyp)
            all_samples.append(
                Sample(
                    index      = batch_start + i,
                    reference  = ref,
                    hypothesis = hyp,
                    wer        = sample_wer,
                    cer        = sample_cer,
                )
            )

        done = min(batch_start + BATCH_SIZE, len(indices))
        print(f"  [{done}/{len(indices)}] processed ...", end="\r")

    print()

    # ── Aggregate metrics ─────────────────────────────────────────────────────
    avg_wer, avg_cer, refs, hyps = evaluate(all_samples)

    print("\n" + "=" * 60)
    print(f"  Average WER : {avg_wer * 100:.2f}%")
    print(f"  Average CER : {avg_cer * 100:.2f}%")
    print("=" * 60)

    # ── Best / Worst 5 ────────────────────────────────────────────────────────
    sorted_by_wer = sorted(all_samples, key=lambda s: s.wer)
    best_5  = sorted_by_wer[:5]
    worst_5 = sorted_by_wer[-5:]

    print("\n--- Best 5 samples (lowest WER) ---")
    for s in best_5:
        print(f"  [{s.index}] WER={s.wer:.3f}  REF: {s.reference!r}")
        print(f"              HYP: {s.hypothesis!r}")

    print("\n--- Worst 5 samples (highest WER) ---")
    for s in worst_5:
        print(f"  [{s.index}] WER={s.wer:.3f}  REF: {s.reference!r}")
        print(f"              HYP: {s.hypothesis!r}")

    # ── Save results ──────────────────────────────────────────────────────────
    metrics = {
        "model"   : MODEL_ID,
        "language": LANGUAGE,
        "split"   : "test",
        "n_samples": len(all_samples),
        "avg_wer_pct": round(avg_wer * 100, 4),
        "avg_cer_pct": round(avg_cer * 100, 4),
    }
    (RESULTS_DIR / "part_a_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2)
    )

    examples = {
        "best_5" : [asdict(s) for s in best_5],
        "worst_5": [asdict(s) for s in worst_5],
    }
    (RESULTS_DIR / "part_a_examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2)
    )

    with open(RESULTS_DIR / "part_a_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "reference", "hypothesis", "wer", "cer"])
        writer.writeheader()
        writer.writerows([asdict(s) for s in all_samples])

    print(f"\n[inference] Results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
