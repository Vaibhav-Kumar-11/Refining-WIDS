"""Streamlit UI: text sentiment comparison + speech-to-text -> sentiment pipeline.
Run as: streamlit run app.py
"""
import os
import tempfile

import streamlit as st

from sentiment.predict import predict_tfidf_lr, predict_bow_lr, predict_lstm
from speech.transcribe import transcribe_file

PCA_TSNE_PATH = os.path.join(os.path.dirname(__file__), "outputs", "pca_tsne.png")

st.set_page_config(page_title="Speech-to-Text & Sentiment", layout="centered")

st.title("AI-Powered Speech-to-Text & Sentiment Pipeline")
st.caption("TF-IDF/BoW + Logistic Regression, an LSTM, and a Hugging Face Whisper ASR pipeline over the IMDB sentiment task.")

tab1, tab2 = st.tabs(["Text Sentiment", "Speech-to-Text → Sentiment"])

with tab1:
    st.subheader("Compare TF-IDF+LR, BoW+LR, and LSTM")
    text_input = st.text_area(
        "Enter a review or any text:",
        "This movie was absolutely wonderful, the acting was superb!",
        height=100,
    )
    if st.button("Classify text"):
        label1, conf1 = predict_tfidf_lr(text_input)
        label2, conf2 = predict_bow_lr(text_input)
        label3, conf3 = predict_lstm(text_input)
        col1, col2, col3 = st.columns(3)
        col1.metric("TF-IDF + LR", label1, f"{conf1:.0%} conf.")
        col2.metric("BoW + LR", label2, f"{conf2:.0%} conf.")
        col3.metric("LSTM", label3, f"{conf3:.0%} conf.")

    st.divider()
    st.subheader("Feature-space visualization")
    if os.path.exists(PCA_TSNE_PATH):
        st.image(PCA_TSNE_PATH, caption="TF-IDF -> PCA -> t-SNE projection, colored by true sentiment")
    else:
        st.info("Run `python -m sentiment.visualize` to generate this plot.")

with tab2:
    st.subheader("Upload audio to transcribe + classify")
    audio_file = st.file_uploader("Upload a short WAV/MP3/FLAC clip", type=["wav", "mp3", "m4a", "flac"])
    if audio_file is not None:
        st.audio(audio_file)
        if st.button("Transcribe & classify"):
            suffix = os.path.splitext(audio_file.name)[1] or ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_file.getbuffer())
                tmp_path = tmp.name
            try:
                with st.spinner("Transcribing with Whisper..."):
                    transcript = transcribe_file(tmp_path)
                if transcript:
                    label, confidence = predict_tfidf_lr(transcript)
                    st.write("**Transcript:**", transcript)
                    st.write(f"**Sentiment:** {label} ({confidence:.0%} confidence)")
                else:
                    st.warning("No speech detected in audio.")
            finally:
                os.remove(tmp_path)
