"""
app.py
------
Small Flask API that serves the sentiment + escalation models.

Endpoint:
    POST /predict
    body: { "text": "customer complaint text here" }
    returns: {
        "sentiment": "negative" | "neutral" | "positive",
        "escalation_risk": "high" | "low",
        "escalation_probability": 0.0-1.0,
        "priority": "urgent" | "high" | "normal"
    }
"""

import re
import pickle
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # allow the React dev server to call this API

# ---- load trained artifacts once at startup ----
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)
with open("sentiment_model.pkl", "rb") as f:
    sentiment_model = pickle.load(f)
with open("escalation_model.pkl", "rb") as f:
    escalation_model = pickle.load(f)


def clean_text(text):
    """Same cleaning used during training - has to match or predictions will be off."""
    text = str(text).lower()
    text = re.sub(r"x{2,}", " ", text)
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if not data or "text" not in data or not data["text"].strip():
        return jsonify({"error": "Please provide non-empty 'text' field"}), 400

    raw_text = data["text"]
    cleaned = clean_text(raw_text)
    X = vectorizer.transform([cleaned])

    sentiment = sentiment_model.predict(X)[0]
    escalation_prob = float(escalation_model.predict_proba(X)[0][1])
    escalation_pred = int(escalation_model.predict(X)[0])

    # simple priority rule: negative sentiment + high escalation prob = urgent
    if escalation_pred == 1 and sentiment == "negative":
        priority = "urgent"
    elif escalation_pred == 1:
        priority = "high"
    else:
        priority = "normal"

    return jsonify({
        "sentiment": sentiment,
        "escalation_risk": "high" if escalation_pred == 1 else "low",
        "escalation_probability": round(escalation_prob, 3),
        "priority": priority
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
