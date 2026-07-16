# Customer Complaint Sentiment & Escalation Risk Prediction

A small NLP project on real CFPB (Consumer Financial Protection Bureau) complaint data.
Given a free-text customer complaint, the model predicts:

1. **Sentiment** — negative / neutral / positive
2. **Escalation risk** — will this complaint likely need real action from the company, or
   will it get closed with just an explanation?

Built as a companion project to an earlier Customer Churn Prediction project
(Flask + React + Random Forest). Same stack, same "keep it simple and explainable" approach.

## Data

- Source: [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/search/)
  (public, real complaints submitted by consumers, not synthetic)
- Filter: Product = "Credit reporting or other personal consumer reports"
- Date range: Jan 16 – Mar 1, 2024
- Raw export: 205,132 rows
- **After keeping only rows with an actual narrative: 52,807 rows.** The CFPB search page's
  "has narrative" checkbox doesn't reliably carry through to the CSV export — about 74% of the
  raw export had a blank narrative field and had to be dropped.

## A label problem I ran into (and how I fixed it)

My first plan was:
`escalated = (company_response == "Closed with monetary relief") OR (timely == "No")`

That sounded reasonable, but when I actually checked the value counts:

| company_response | count |
|---|---|
| Closed with non-monetary relief | 122,041 |
| Closed with explanation | 82,936 |
| Closed with monetary relief | 102 |
| Untimely response | 49 |

Fewer than 400 complaints out of 205k matched "escalated" — about 0.2%. A model trained on
that would just learn to always predict "not escalated" and still be right 99.8% of the time,
which is useless.

I switched the label to:
`escalated = company_response != "Closed with explanation"`

The reasoning: "Closed with explanation" means the company reviewed the complaint and took no
action — just explained their position. Anything else (non-monetary relief, monetary relief,
untimely) means the company actually did something. That gives a much more usable ~55/45 split
and a more honest definition of "this complaint needed real handling."

## Sentiment labels

CFPB data has no ground-truth sentiment field, so sentiment labels were generated with VADER
(a general-purpose lexicon-based sentiment tool) as a **weak label**, not ground truth. This is
a real limitation worth being upfront about: VADER isn't tuned for complaint-style writing, so
"positive" sometimes just means "polite/formal wording" rather than the customer being happy.
A stretch goal would be to hand-label a few hundred examples and check how well VADER agrees
with a human.

## Pipeline

```
data/            cleaned + labeled CSV
notebooks/       eda.ipynb — class balance, narrative length, missing data
model/           train.py — trains + saves both models
backend/         Flask API (/predict)
frontend/        React dashboard
```

### Model

- TF-IDF (10,000 features, unigrams + bigrams) shared across both tasks
- Logistic Regression (`class_weight="balanced"`) for both sentiment and escalation
- Kept simple on purpose — no BERT / deep learning. TF-IDF + Logistic Regression is fast to
  train, easy to explain in an interview, and easy to deploy without a GPU. (A DistilBERT
  fine-tune would likely do better and is a natural "next step" to mention.)

### Results (held-out 20% test set, 10,562 rows)

**Sentiment** (vs. VADER weak labels — this mostly measures how well the model reproduces
VADER's labeling, not true customer sentiment):
- Accuracy: 0.90
- Negative F1: 0.92, Positive F1: 0.93, Neutral F1: 0.51 (neutral class is rare and harder)

**Escalation risk**:
- Accuracy: 0.66
- ROC-AUC: 0.71
- This is a realistic, honest number for a proxy label on messy real-world text — not
  overfit, not perfect. Text alone (no company, no issue category, no state) only carries so
  much signal about what a company will eventually do.

## Running it

**1. Train the models** (already done, artifacts are in `backend/`)
```bash
cd model
pip install -r ../backend/requirements.txt vaderSentiment
python train.py
```

**2. Start the API**
```bash
cd backend
pip install -r requirements.txt
python app.py
# runs on http://localhost:5000
```

**3. Start the dashboard**
```bash
cd frontend
npm install
npm run dev
# opens on http://localhost:5173
```

Paste a complaint into the dashboard, or use one of the example buttons, and hit Analyze.

## Honest limitations / next steps

- Escalation label is a **proxy**, not a direct measure of "this complaint was escalated to a
  human." CFPB doesn't expose that field.
- Sentiment is a **weak label** from VADER, not human-annotated.
- Data covers one product category and a 6-week window — a real deployment would need more
  time coverage and more product categories to generalize.
- Next step worth trying: fine-tune DistilBERT on the same labels and compare against this
  TF-IDF baseline; add structured features (issue category, state, company) alongside the text.
