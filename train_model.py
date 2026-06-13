"""
# imports and data loading
import pandas as pd
import numpy as np
import re, joblib
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Load data
fake = pd.read_csv("data/fake.csv")
real = pd.read_csv("data/true.csv")

# Add labels: 0 = fake, 1 = real
fake["label"] = 0
real["label"] = 1

# Combine into one dataset
df = pd.concat([fake, real], ignore_index=True)
print(f"Total articles: {len(df)}")

# text cleaning function
def clean_text(text):
  if pd.isna(text): return "" # handle missing values
  text = str(text).lower() # lowercase
  text = re.sub(r"http+|www+", "", text) # remove URLs
  text = re.sub(r"[^a-z]", "", text) # letters only
  tokens = text.split()
  tokens = [lemmatizer.lemmatize(t)
            for t in tokens
            if t not in stop_words and len(t) > 2]
  return " ".join(tokens)

# Combine title + body, then clean
df["content"] = df["title"] + " " + df["text"]
df["cleaned"] = df["content"].apply(clean_text)
print("Cleaning done.")

X_train, X_test, y_train, y_test = train_test_split(
    df["cleaned"], df["label"],
    test_size=0.2, random_state=42, stratify=df["label"]
)
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)
print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

joblib.dump(model,      "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("Saved: model.pkl and vectorizer.pkl")
"""
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()                    # lowercase everything
    text = re.sub(r'http\S+', '', text)   # remove URLs
    text = re.sub(r'[^a-z\s]', '', text) # keep letters only
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens
              if t not in stop_words and len(t) > 2]
    return ' '.join(tokens)
print(clean_text("BREAKING: Scientists say this CURES cancer!"))

import pandas as pd

# Load both files
fake = pd.read_csv('data/Fake.csv')
real = pd.read_csv('data/True.csv')

# Add labels: 0 = fake, 1 = real
fake['label'] = 0
real['label'] = 1

# Combine title + text into one column
fake['content'] = fake['title'] + ' ' + fake['text']
real['content'] = real['title'] + ' ' + real['text']

# Merge into one dataframe
df = pd.concat([fake[['content', 'label']],
                real[['content', 'label']]])
df = df.dropna().reset_index(drop=True)

# Clean all text (this takes ~2 minutes — be patient)
df['cleaned'] = df['content'].apply(clean_text)
print("Dataset ready. Shape:", df.shape)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# Split into train (80%) and test (20%)
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned'], df['label'],
    test_size=0.2, random_state=42, stratify=df['label']
)

# Convert text to numbers
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
X_train_vec = vectorizer.fit_transform(X_train) # learn vocab from TRAIN only
X_test_vec = vectorizer.transform(X_test) # just apply to test

# Train the model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# Evaluate
y_pred = model.predict(X_test_vec)
print(classification_report(y_test, y_pred,
      target_names=['Fake', 'Real']))

import os
os.makedirs('model', exist_ok=True)  # creates the folder if it doesn't exist

# Save model and vectorizer
joblib.dump(model, 'model/model.pkl')
joblib.dump(vectorizer, 'model/vectorizer.pkl')
print("Model saved!")
