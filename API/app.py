
import re
import html
import json
import unicodedata
import joblib
import numpy as np

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent

with open(
    BASE_DIR / "best_model_metadata.json",
    "r",
    encoding="utf-8"
) as file:
    metadata = json.load(file)

feature_name = metadata["best_feature"]

vectorizer_files = {
    "BoW": "bow_vectorizer.pkl",
    "Word TF-IDF": "word_tfidf_vectorizer.pkl",
    "Character TF-IDF": "char_tfidf_vectorizer.pkl"
}

if feature_name not in vectorizer_files:
    raise ValueError("Unsupported feature type.")

model = joblib.load(
    BASE_DIR / "optimized_sentiment_model.pkl"
)

vectorizer = joblib.load(
    BASE_DIR / vectorizer_files[feature_name]
)

app = FastAPI(
    title="Bengali Sentiment Analysis API",
    description="Predict sentiment from Bengali text.",
    version="1.0.0"
)


class SentimentRequest(BaseModel):
    text: str


def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\\ufeff", "")
    text = re.sub(r"[\\u200b\\u200c\\u200d\\u2060]", "", text)
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(
        r"https?://\\S+|www\\.\\S+",
        " URL ",
        text
    )
    text = re.sub(r"[\\r\\n\\t]+", " ", text)
    text = re.sub(r"\\s+", " ", text)
    return text.strip()


@app.get("/")
def home():
    return {
        "message": "Bengali Sentiment Analysis API is running."
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "feature_type": feature_name
    }


@app.post("/predict")
def predict(request: SentimentRequest):
    if not request.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty."
        )

    cleaned_text = clean_text(request.text)

    if not cleaned_text:
        raise HTTPException(
            status_code=400,
            detail="No usable text found."
        )

    features = vectorizer.transform([cleaned_text])
    prediction = model.predict(features)[0]

    result = {
        "input_text": request.text,
        "predicted_label": int(prediction)
    }

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        result["confidence"] = float(np.max(probabilities))

    return result
