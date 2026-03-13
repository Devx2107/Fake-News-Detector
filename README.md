# 🧠 TruthLens AI — Fake News Detector

A machine learning web app that detects fake news and misinformation in real time.

**Live Demo:** *(add your Streamlit URL here)*

---

## How it works

1. Paste any news headline, article, or claim into the text box
2. The app runs it through a trained Logistic Regression model (97.6% accuracy)
3. A hybrid scoring system combines the ML prediction with linguistic credibility signals
4. You get a verdict (Fake / Real), trust score, category, and explanation

## ML Model

- **Algorithm:** Logistic Regression with TF-IDF vectorization (bigrams, 20,000 features)
- **Dataset:** 20,800 labelled news articles
- **Accuracy:** 97.6% on test set
- **Labels:** 0 = Real News, 1 = Fake News

## Tech Stack

- Python 3
- scikit-learn (model + vectorizer)
- Streamlit (UI + hosting)

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Project Structure

```
├── streamlit_app.py       # Main app
├── fake_news_model.pkl    # Trained LogisticRegression model
├── vectorizer.pkl         # Trained TF-IDF vectorizer
├── train_model.py         # Script to retrain the model
├── Fake_news_Detection.ipynb  # Original research notebook
├── requirements.txt
└── .gitignore
```

## Dataset

Uses the [Fake News Detection dataset](https://www.kaggle.com/code/alihassanml/fake-news-detection) from Kaggle.
The dataset is not included in this repo due to size — download `train.csv` from Kaggle to retrain.
