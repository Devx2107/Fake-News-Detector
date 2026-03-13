"""
train_model.py
--------------
Retrain the fake news detection model from scratch.

Requirements:
    pip install pandas scikit-learn

Dataset:
    Download train.csv from:
    https://www.kaggle.com/code/alihassanml/fake-news-detection
    Place it in the same folder as this script.

Usage:
    python train_model.py
"""

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ── Load dataset ──────────────────────────────────────────────
df = pd.read_csv("train.csv")

# ── Fill missing values ───────────────────────────────────────
df = df.fillna("")

# ── Feature: author + title (matches original notebook) ───────
df["content"] = df["author"] + " " + df["title"]

X = df["content"]
y = df["label"]   # 0 = Real, 1 = Fake

# ── TF-IDF vectorization ──────────────────────────────────────
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=20000,
    ngram_range=(1, 2)
)
X_vec = vectorizer.fit_transform(X)

# ── Train / test split ────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# ── Train model ───────────────────────────────────────────────
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ── Evaluate ──────────────────────────────────────────────────
pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
print(classification_report(y_test, pred, target_names=["Real", "Fake"]))

# ── Save ──────────────────────────────────────────────────────
pickle.dump(model,      open("fake_news_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl",       "wb"))
print("✅ Model and vectorizer saved successfully.")
