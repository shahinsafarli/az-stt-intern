"""
dataset.py — Mozilla Common Voice Azerbaijani dataset loader.

Loads the `az` split from Hugging Face (mozilla-foundation/common_voice_17_0)
and applies the necessary audio preprocessing for Whisper inference.
"""

from datasets import load_dataset, Audio
from transformers import WhisperFeatureExtractor


def load_common_voice_az(split: str = "test", num_samples: int | None = None):
    """
    Load the Azerbaijani Common Voice dataset.

    Args:
        split: Dataset split — "train", "validation", or "test".
        num_samples: If set, truncate the split to this many samples (useful
                     for quick experiments and fine-tuning on a small subset).

    Returns:
        A HuggingFace Dataset object with columns:
            - audio        (dict with array, sampling_rate, path)
            - sentence     (reference transcription)
    """
    print(f"[dataset] Loading Common Voice az — split='{split}' ...")
    ds = load_dataset(
        "mozilla-foundation/common_voice_17_0",
        "az",
        split=split,
        trust_remote_code=True,
    )

    # Keep only the columns we need
    ds = ds.select_columns(["audio", "sentence"])

    # Resample audio to 16 kHz (Whisper's expected sample rate)
    ds = ds.cast_column("audio", Audio(sampling_rate=16_000))

    if num_samples is not None:
        ds = ds.select(range(min(num_samples, len(ds))))

    print(f"[dataset] Loaded {len(ds)} samples.")
    return ds


def clean_text(text: str) -> str:
    """
    Normalise a reference or hypothesis transcription before WER/CER
    computation.

    Steps
    -----
    * Lowercase
    * Strip leading/trailing whitespace
    * Collapse multiple internal spaces
    """
    import re
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text
