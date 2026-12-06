# Bengali Sentiment Analysis Using Machine Learning

An end-to-end Natural Language Processing (NLP) project that classifies sentiment in Bengali text using traditional machine learning techniques and exposes predictions through a FastAPI application.

## Project Overview

This project explores Bengali sentiment classification through text preprocessing, feature extraction, model comparison, hyperparameter optimization, and API development.

The trained model is integrated into a REST API so users can submit Bengali text and receive a predicted sentiment class.

## Dataset

- **Dataset:** BLUGE Bengali Sentiment Classification
- **Source:** `nahid-hub/BLUGE-bengali-sentiment-classification`
- **Training samples:** 17,836
- **Validation samples:** 2,230
- **Test samples:** 2,230
- **Total samples:** 22,296
- **Input column:** `text`
- **Target column:** `label`

## Project Workflow

1. Data loading and exploration
2. Bengali text preprocessing and Unicode normalization
3. Feature extraction using:
   - Bag of Words (BoW)
   - Word-level TF-IDF
   - Character-level TF-IDF
4. Model comparison:
   - Logistic Regression
   - Multinomial Naive Bayes
   - Linear Support Vector Machine
5. Hyperparameter optimization
6. Prediction pipeline development
7. FastAPI application development
8. Cloud deployment

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- NLP and text preprocessing
- CountVectorizer
- TF-IDF
- Logistic Regression
- Multinomial Naive Bayes
- Linear SVM
- GridSearchCV
- FastAPI
- Uvicorn
- Google Colab
- Git and GitHub

## Model Evaluation

Replace the placeholders below with your actual experimental results.

| Metric | Final model |
|---|---:|
| Validation Accuracy | [Insert result] |
| Validation Macro F1 | [Insert result] |
| Test Accuracy | [Insert result] |
| Test Macro F1 | [Insert result] |

**Selected feature extraction method:** [Insert method]

**Selected model:** [Insert model]

**Optimized hyperparameters:** [Insert parameters]

See the `reports/` directory for the model comparison, classification report, and confusion matrix.

## API Usage

The application provides these endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Application health check |
| POST | `/predict` | Predict sentiment from Bengali text |

### Example request

```json
{
  "text": "এই পণ্যটি খুব ভালো।"
}
```

### Example response

```json
{
  "input_text": "এই পণ্যটি খুব ভালো।",
  "predicted_label": 1
}
```

The numeric label above is illustrative. Check the actual response and dataset label mapping before interpreting it.

## Run Locally

Install the dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## Live Demo

**API URL:** [Insert your actual Render URL]

**API Documentation:** [Insert your Render URL followed by `/docs`]

## Repository Structure

```text
bangla-sentiment-analysis/
├── api/
├── dataset/
├── models/
├── reports/
├── notebooks/
└── README.md
```

## Future Improvements

- Fine-tune a Bengali pretrained Transformer model such as BanglaBERT.
- Add a user-friendly web interface.
- Improve handling of spelling variations and informal Bengali.
- Add automated API tests and continuous integration.
- Monitor model performance on new data.

## Author

**Tanmoy Dhar**

GitHub: https://github.com/tanmoyd6855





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
