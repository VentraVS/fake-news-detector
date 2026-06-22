# Fake News Detector

ML-powered fake news detection system with a FastAPI backend,
JavaScript frontend, Oracle DB integration, and Chrome extension.

## Demo
<img width="1828" height="897" alt="image" src="https://github.com/user-attachments/assets/669f86b2-445f-4212-8d4d-7d84f7b48891" />


## Tech Stack
- Python, FastAPI, scikit-learn, NLTK, spaCy
- TF-IDF vectorisation + Logistic Regression
- Oracle Database XE
- JavaScript frontend + Chrome extension

## Model Performance
- Accuracy: 99% on ISOT dataset (44,898 articles)
- F1-score: 0.99 for both Fake and Real classes

## Setup
```bash
git clone https://github.com/yourusername/fake-news-detector
cd fake-news-detector
pip install -r requirements.txt
python train_model.py
uvicorn app:app --reload
```

## Dataset
ISOT Fake News Dataset from Kaggle (not included — download separately)

## Features
- Real/Fake classification with confidence score
- Top words that influenced the prediction
- Prediction history stored in Oracle DB
- Chrome extension for in-browser detection

## Author
Veena Samyutha Ventrapragada
