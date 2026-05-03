#!/usr/bin/env python3
"""
IMDB Sentiment Analysis - Gradio Demo App
Week 7: Deployment
Beni Suef National University - Deep Learning Lab
"""

import numpy as np
import pickle
import gradio as gr
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ── Load model and config
print("Loading model...")
model      = load_model("sentiment_model.h5")
word_index = pickle.load(open("word_index.pkl", "rb"))
config     = pickle.load(open("config.pkl", "rb"))

vocab_size = config["vocab_size"]
maxlen     = config["maxlen"]
print(f"Model loaded! vocab_size={vocab_size}, maxlen={maxlen}")


# ── Preprocessing
def encode_review(text, word_index, vocab_size=20000, maxlen=300):
    words  = text.lower().split()
    seq    = [word_index.get(w, 2) + 3 for w in words]
    seq    = [min(idx, vocab_size - 1) for idx in seq]
    padded = pad_sequences([seq], maxlen=maxlen)
    return padded


# ── Prediction function
def predict_sentiment(review_text):
    if not review_text.strip():
        return "⚠️ Please enter a review.", "N/A", "No input provided."

    encoded = encode_review(review_text, word_index, vocab_size, maxlen)
    prob    = float(model.predict(encoded, verbose=0)[0][0])

    if prob > 0.5:
        sentiment  = "🟢 POSITIVE"
        confidence = prob
        detail     = f"The model believes this is a POSITIVE review.\nRaw probability: {prob:.4f}"
    else:
        sentiment  = "🔴 NEGATIVE"
        confidence = 1 - prob
        detail     = f"The model believes this is a NEGATIVE review.\nRaw probability: {prob:.4f}"

    confidence_pct = f"{confidence * 100:.1f}%"
    return sentiment, confidence_pct, detail


# ── Gradio UI
with gr.Blocks(theme=gr.themes.Soft(), title="IMDB Sentiment Analysis") as demo:

    gr.Markdown("""
    # 🎬 IMDB Movie Review Sentiment Analysis
    ### Conv1D + Bidirectional LSTM — Beni Suef National University
    **Deep Learning Lab | Week 7: Deployment**
    ---
    """)

    with gr.Row():
        with gr.Column(scale=2):
            review_input = gr.Textbox(
                label="📝 Movie Review",
                placeholder="Enter your movie review here...",
                lines=6
            )
            with gr.Row():
                submit_btn = gr.Button("🔍 Analyze Sentiment", variant="primary", scale=2)
                clear_btn  = gr.Button("🗑️ Clear", scale=1)

        with gr.Column(scale=1):
            sentiment_out  = gr.Textbox(label="🏷️ Sentiment",   interactive=False, lines=1)
            confidence_out = gr.Textbox(label="📊 Confidence",  interactive=False, lines=1)
            detail_out     = gr.Textbox(label="📋 Details",      interactive=False, lines=4)

    gr.Markdown("### 💡 Try these examples:")
    gr.Examples(
        examples=[
            ["This movie was absolutely brilliant! The acting was superb and the story kept me on the edge of my seat."],
            ["Terrible film. Completely boring and predictable. Total waste of time and money."],
            ["An okay movie. Some parts were enjoyable but overall it felt too long and the ending was weak."],
            ["One of the best films of the decade. Breathtaking visuals and an emotionally powerful story."],
            ["Not what I expected. The trailer was misleading. Some good moments but mostly disappointing."],
        ],
        inputs=review_input
    )

    submit_btn.click(
        fn=predict_sentiment,
        inputs=review_input,
        outputs=[sentiment_out, confidence_out, detail_out]
    )

    clear_btn.click(
        fn=lambda: ("", "", "", ""),
        outputs=[review_input, sentiment_out, confidence_out, detail_out]
    )

    gr.Markdown("""
    ---
    **Model:** Conv1D + Bidirectional LSTM &nbsp;|&nbsp;
    **Dataset:** IMDB 50K Reviews &nbsp;|&nbsp;
    **Accuracy:** ~90%
    """)


if __name__ == "__main__":
    demo.launch(share=True)
