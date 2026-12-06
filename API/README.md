# Bengali Sentiment Analysis API

An end-to-end Bengali NLP project that predicts sentiment
from Bengali text using a machine learning model.

## Features

- Bengali text preprocessing
- Bag of Words and TF-IDF feature extraction
- Machine learning model comparison and optimization
- FastAPI prediction endpoint
- Interactive API documentation

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- NLP and TF-IDF
- FastAPI
- Uvicorn

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | API welcome message |
| GET | /health | Health check |
| POST | /predict | Predict sentiment |

## Run Locally

Install dependencies:

    pip install -r requirements.txt

Start the API:

    uvicorn app:app --host 0.0.0.0 --port 8000

Open API documentation:

    http://127.0.0.1:8000/docs

## Prediction Request

    {
        "text": "এই পণ্যটি খুব ভালো।"
    }

The API returns the predicted numeric class label.
