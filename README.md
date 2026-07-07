# AI-Powered Speech-to-Text & Sentiment Pipeline

A from-scratch rebuild of my **WiDS 5.O (Winter in Data Science)** capstone — "Speech to Text Engine" (UID 40) — a 6-week NLP + speech curriculum. The original work lived in Google Colab notebooks that I lost access to; this repo reproduces and extends that scope as clean, reproducible scripts instead of notebooks, with results computed fresh rather than copied from memory.

Two halves feeding one demo app:
1. **Text sentiment** — classical (TF-IDF/BoW + Logistic Regression) vs. deep learning (LSTM) sentiment classifiers on IMDB reviews, plus a PCA → t-SNE visualization of the feature space.
2. **Speech-to-text** — a pretrained Hugging Face Whisper model transcribes audio, and the transcript is fed straight into the sentiment classifier above, end to end.

Both are wired into one Streamlit app.

## Results

All numbers below are produced directly by the scripts in this repo (see `outputs/metrics.json`) — nothing here is estimated.

| Model | Accuracy | F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 87.3% | 0.873 |
| Bag-of-Words + Logistic Regression | 85.1% | 0.848 |
| LSTM (PyTorch, from scratch) | 80.1% | 0.790 |

- Trained/evaluated on an 8,000 / 2,000 train/test split of IMDB reviews (balanced), cleaned with NLTK (HTML-strip, stopword removal, lemmatization).
- The LSTM slightly trails the linear baselines — expected for a small embedding trained from scratch on 8k examples; classical bag-of-words features are a strong, hard-to-beat baseline at this data scale.

**Feature-space visualization:** the fitted TF-IDF space (5,000 dims) is reduced via PCA to 50 dims (99% reduction) as a standard pre-step for t-SNE, then projected to 2D across 5,000 reviews. Silhouette score against true sentiment labels: 0.055 — modest, and that's a genuine finding: sentiment classes overlap much more in a 2D projection than, say, topic clusters would, even though the same TF-IDF space is linearly separable enough for the classifier above to hit 87%.

**Speech-to-text:** `openai/whisper-tiny.en` evaluated on the standard `librispeech_asr_dummy` benchmark (73 clips) achieves **10.3% Word Error Rate**, after normalizing away punctuation/casing differences between Whisper's natural output and LibriSpeech's punctuation-free references (raw comparison overstates WER — see Implementation notes).

## Architecture

```
sentiment/
  data.py            # IMDB load + NLTK cleaning + balanced subsampling (cached to data/)
  train_classical.py # TF-IDF/BoW + Logistic Regression
  train_lstm.py       # PyTorch embedding + LSTM classifier
  visualize.py         # PCA -> t-SNE plot + silhouette score
  predict.py           # loads saved models, predicts sentiment for arbitrary text
speech/
  transcribe.py        # Whisper transcription + WER evaluation
  pipeline.py           # audio file -> transcript -> sentiment, end to end
app.py                  # Streamlit UI: text-comparison tab + audio tab
run_all.py              # trains everything in the right order
```

## Running it

```
pip install -r requirements.txt
python run_all.py                 # trains classical + LSTM models, builds the visualization
python -m speech.transcribe        # runs the Whisper WER evaluation
streamlit run app.py               # launches the demo UI
```

## Implementation notes

- **LSTM uses packed sequences.** IMDB reviews vary a lot in length (median ~88 tokens after cleaning, padded to 200) — feeding padded zeros straight into the LSTM lets the hidden state keep changing over pure padding steps and quietly destroys the learned signal. `pack_padded_sequence` tells the LSTM each sequence's real length so it stops at the actual last token.
- **Whisper is called via `WhisperProcessor` + `WhisperForConditionalGeneration` directly, not `transformers.pipeline()`.** The installed transformers version's ASR pipeline throws on raw numpy-array input (a `num_frames` KeyError that only its ffmpeg file-path branch avoids), and ffmpeg isn't set up on this machine either. The lower-level processor/model API sidesteps both and is the more fundamental interface anyway.
- **WER is computed after normalizing case and punctuation.** Whisper outputs natural punctuation and capitalization; LibriSpeech references are uppercase with none. Comparing them raw counts every trailing period as a word error and roughly doubles the true WER.
- **PCA is fit on the same TF-IDF vectorizer used to train the classifier**, not a separate one — the visualization reduces the literal feature space the model operates on.
