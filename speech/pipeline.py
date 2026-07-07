"""End-to-end pipeline: audio -> Whisper transcription -> TF-IDF+LR sentiment classification.
Run as: python -m speech.pipeline <audio_file_path>
"""
import sys

from speech.transcribe import transcribe_file
from sentiment.predict import predict_tfidf_lr


def transcribe_and_classify(audio_path: str):
    transcript = transcribe_file(audio_path)
    if not transcript:
        return {"transcript": "", "sentiment": None, "confidence": None}
    label, confidence = predict_tfidf_lr(transcript)
    return {"transcript": transcript, "sentiment": label, "confidence": confidence}


if __name__ == "__main__":
    path = sys.argv[1]
    result = transcribe_and_classify(path)
    print(f"Transcript: {result['transcript']}")
    if result["sentiment"]:
        print(f"Sentiment: {result['sentiment']} (confidence: {result['confidence']:.2f})")
    else:
        print("No speech detected.")
