"""
train.py
---------
Trains two simple, explainable models on the CFPB complaint narratives:

1. Sentiment classifier   (negative / neutral / positive)
2. Escalation classifier  (will this complaint need escalated handling?)

Both use TF-IDF features + Logistic Regression. Kept deliberately simple
(no deep learning) so it's easy to explain in an interview, fast to train,
and easy to deploy behind a small Flask API.
"""

import pandas as pd
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

DATA_PATH = "../data/complaints_labeled.csv"


def clean_text(text):
    """Basic text cleanup: lowercase, strip URLs/numbers/redaction markers."""
    text = str(text).lower()
    text = re.sub(r"x{2,}", " ", text)          # CFPB redacts PII as xxxx
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    df["clean_narrative"] = df["narrative"].apply(clean_text)

    # Shared train/test split (same rows for both tasks so results are comparable)
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["escalated"]
    )
    print(f"Train size: {len(train_df)}  Test size: {len(test_df)}")

    # Shared TF-IDF vectorizer for both tasks
    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=5,
        stop_words="english"
    )
    X_train = vectorizer.fit_transform(train_df["clean_narrative"])
    X_test = vectorizer.transform(test_df["clean_narrative"])

    # ---------------- Sentiment model ----------------
    print("\n=== Training sentiment model ===")
    y_train_sent = train_df["sentiment"]
    y_test_sent = test_df["sentiment"]

    sentiment_model = LogisticRegression(max_iter=1000, class_weight="balanced")
    sentiment_model.fit(X_train, y_train_sent)

    sent_preds = sentiment_model.predict(X_test)
    print(classification_report(y_test_sent, sent_preds))

    # ---------------- Escalation model ----------------
    print("\n=== Training escalation model ===")
    y_train_esc = train_df["escalated"]
    y_test_esc = test_df["escalated"]

    escalation_model = LogisticRegression(max_iter=1000, class_weight="balanced")
    escalation_model.fit(X_train, y_train_esc)

    esc_preds = escalation_model.predict(X_test)
    esc_probs = escalation_model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test_esc, esc_preds))
    auc = roc_auc_score(y_test_esc, esc_probs)
    print(f"Escalation ROC-AUC: {auc:.3f}")
    print("Confusion matrix:\n", confusion_matrix(y_test_esc, esc_preds))

    # ---------------- Save everything ----------------
    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open("sentiment_model.pkl", "wb") as f:
        pickle.dump(sentiment_model, f)
    with open("escalation_model.pkl", "wb") as f:
        pickle.dump(escalation_model, f)

    print("\nSaved vectorizer.pkl, sentiment_model.pkl, escalation_model.pkl")


if __name__ == "__main__":
    main()
