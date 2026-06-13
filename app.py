"""import streamlit as st
import joblib, re, numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="Fake News Detector", layout="wide")

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Cache: loads model once, not on every click
@st.cache_resource
def load_model():
  model = joblib.load("model.pkl")
  vectorizer = joblib.load("vectorizer.pkl")
  return model, vectorizer

model, vectorizer = load_model()

def clean_text(text):
  if not text: return ""
  text = str(text).lower()
  text = re.sub(r"http+|www+", "", text)
  text = re.sub(r"[^a-z]", "", text)
  tokens = text.split()
  tokens = [lemmatizer.lemmatize(t) for t in tokens
            if t not in stop_words and len(t) > 2]
  return " ".join(tokens)

st.title("🔍 Fake News Detector")

article = st.text_area("Paste article text", height=200)

if st.button("Analyse", type="primary"):
  if not article.strip():
    st.warning("Please paste an article first.")
  else:
    with st.spinner("Analysing..."):
      cleaned = clean_text(article)
      vec = vectorizer.transform([cleaned])
      pred = model.predict(vec)[0]
      proba = model.predict_proba(vec)[0]
      conf = proba[pred] * 100

    if pred == 0:
      st.error(f"⚠ FAKE — {conf:.1f}% confidence")
    else:
      st.success(f"✓ REAL — {conf:.1f}% confidence")
    st.progress(int(conf))

"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import joblib, re, nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import oracledb
import numpy as np
from dotenv import load_dotenv
import os
load_dotenv()

conn = oracledb.connect(
  user=os.getenv("ORACLE_USER"),
  password=os.getenv("ORACLE_PASSWORD"),
  dsn=os.getenv("ORACLE_DSN")
)

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"],
    allow_methods=["*"], allow_headers=["*"])

# Load model ONCE at startup (not per request)
model = joblib.load('model/model.pkl')
vectorizer = joblib.load('model/vectorizer.pkl')
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|[^a-z\s]', '', text)
    tokens = [lemmatizer.lemmatize(t) for t in
              text.split() if t not in stop_words]
    return ' '.join(tokens)

class ArticleInput(BaseModel):
    text: str

conn = oracledb.connect(
    user="VEENA",
    password="Veenasql0711",
    dsn="localhost/xepdb1"
)

@app.post('/predict')
def predict(article: ArticleInput):
    cleaned    = clean_text(article.text)
    vectorised = vectorizer.transform([cleaned])
    label      = model.predict(vectorised)[0]
    proba      = model.predict_proba(vectorised)[0]
    
    fake_prob = round(float(proba[0]) * 100, 1)
    real_prob = round(float(proba[1]) * 100, 1)
    confidence = round(float(max(proba)) * 100, 1)

    # Trusted news domains — if article comes from these, boost real score
    trusted_domains = [
        "ndtv.com", "bbc.com", "reuters.com", "apnews.com",
        "thehindu.com", "hindustantimes.com", "timesofindia.com",
        "theguardian.com", "nytimes.com", "washingtonpost.com",
        "indianexpress.com", "livemint.com", "businessstandard.com"
    ]

    # Check if article text contains a trusted domain reference
    article_lower = article.text.lower()
    from_trusted  = any(domain in article_lower for domain in trusted_domains)

    # Apply confidence adjustment
    if from_trusted and label == 0:  # model says FAKE but source is trusted
        confidence = confidence - 15  # reduce confidence in FAKE verdict

    # Three-tier labelling
    if label == 0 and confidence >= 85:
        label_str = "FAKE"
    elif label == 0 and confidence >= 70:
        label_str = "UNCERTAIN"
    elif label == 0:
        label_str = "UNCERTAIN"
    else:
        label_str = "REAL"

    # Save to Oracle
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO predictions(article, label, confidence) VALUES(:1, :2, :3)",
        [article.text, label_str, confidence]
    )
    conn.commit()

    # Top words
    feature_names = vectorizer.get_feature_names_out()
    coefficients  = model.coef_[0]
    vec_array     = vectorised.toarray()[0]

    word_scores = {
        feature_names[i]: float(vec_array[i] * coefficients[i])
        for i in np.where(vec_array > 0)[0]
    }
    top_words = sorted(word_scores, key=word_scores.get,
                       reverse=label==1)[:8]

    return {
        "label":      label_str,
        "confidence": confidence,
        "top_words":  top_words,
        "fake_prob":  fake_prob,
        "real_prob":  real_prob
    }


@app.get('/history')
def history():
    cursor = conn.cursor()
    cursor.execute(
        "SELECT label, confidence, created_at "
        "FROM predictions ORDER BY created_at DESC "
        "FETCH FIRST 20 ROWS ONLY"
    )
    rows = cursor.fetchall()
    return [
        {"label": r[0], "confidence": r[1], "time": str(r[2])}
        for r in rows
    ]

app.mount("/", StaticFiles(directory="frontend", html=True), name="static")
