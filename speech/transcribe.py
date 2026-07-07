"""Speech-to-text via a pretrained Hugging Face Whisper model, with WER evaluation.

Uses the WhisperProcessor + WhisperForConditionalGeneration classes directly rather than the
transformers.pipeline() wrapper: the installed transformers version's ASR pipeline throws a
KeyError('num_frames') on raw numpy-array input (only its ffmpeg file-path path sets that field),
and ffmpeg isn't available on this machine either. The processor/model API is the lower-level,
more stable surface and sidesteps both issues.

Run as: python -m speech.transcribe
"""
import io
import json
import os
import re

import librosa
import soundfile as sf
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from datasets import load_dataset, Audio
from jiwer import wer

OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
MODEL_NAME = "openai/whisper-tiny.en"
SAMPLE_RATE = 16000

_punct_re = re.compile(r"[^\w\s']")


def _normalize(text: str) -> str:
    """Lowercase and strip punctuation so Whisper's natural punctuation/casing isn't
    counted as word errors against LibriSpeech's punctuation-free uppercase references."""
    text = text.lower()
    text = _punct_re.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()

_processor = None
_model = None


def _load_model():
    global _processor, _model
    if _model is None:
        _processor = WhisperProcessor.from_pretrained(MODEL_NAME)
        _model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
        _model.eval()
    return _processor, _model


def transcribe_array(audio_array, sampling_rate):
    processor, model = _load_model()
    inputs = processor(audio_array, sampling_rate=sampling_rate, return_tensors="pt", return_attention_mask=True)
    with torch.no_grad():
        predicted_ids = model.generate(inputs.input_features, attention_mask=inputs.attention_mask)
    text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return text.strip()


def transcribe_file(path):
    audio_array, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return transcribe_array(audio_array, sr)


def evaluate_wer(n_samples=73):
    """Evaluate WER on the standard LibriSpeech ASR dummy benchmark (a small, ungated set HF's own docs use for quick evals)."""
    dataset = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    dataset = dataset.cast_column("audio", Audio(decode=False))
    dataset = dataset.select(range(min(n_samples, len(dataset))))

    predictions, references = [], []
    for sample in dataset:
        audio_array, sr = sf.read(io.BytesIO(sample["audio"]["bytes"]))
        text = transcribe_array(audio_array, sr)
        predictions.append(_normalize(text))
        references.append(_normalize(sample["text"]))

    error_rate = wer(references, predictions)
    print(f"WER on {len(dataset)} samples: {error_rate * 100:.2f}%")

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    metrics_path = os.path.join(OUTPUTS_DIR, "metrics.json")
    existing = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            existing = json.load(f)
    existing["stt"] = {"model": MODEL_NAME, "n_samples": len(dataset), "wer_pct": error_rate * 100}
    with open(metrics_path, "w") as f:
        json.dump(existing, f, indent=2)

    return error_rate


if __name__ == "__main__":
    evaluate_wer()
