# 🧾 Invoice Risk Flagging System

A machine learning classification system that predicts whether an invoice should be flagged for manual review, based on amount discrepancy, delivery delay, and vendor history.

## Problem

Companies process large volumes of vendor invoices. Manually reviewing every single one doesn't scale — but skipping review risks missing overpayments, fraud, or vendor errors. This project automates the first-pass triage: flag only the invoices that show real risk signals, and auto-approve the rest.

## Dataset

Since real invoice/procurement data isn't publicly available (companies don't share this), a synthetic dataset of 1,200 invoices was generated with realistic risk patterns baked in — vendor reliability scores drive the likelihood of amount discrepancies, late deliveries, and past disputes, similar to how real vendor risk behaves.

## Features Used

| Feature | Description |
|---|---|
| `invoice_amount` | Amount on the invoice |
| `expected_amount` | Amount expected based on PO/contract |
| `amount_diff_pct` | % difference between invoice and expected amount |
| `delivery_delay_days` | Days late the delivery was |
| `past_disputes` | Number of past disputes with this vendor |
| `payment_terms_days` | Contractual payment terms |
| `vendor_reliability_score` | Historical reliability score (0-1) |

## Model

**Random Forest Classifier** (scikit-learn), chosen because:
- Works well on structured/tabular data without heavy feature scaling
- Handles non-linear relationships between features
- Provides feature importance — important for explaining *why* an invoice was flagged, which matters in a finance context where black-box decisions aren't acceptable
- `class_weight="balanced"` compensates for the imbalanced dataset (~8% risky invoices, which mirrors real-world fraud/risk rates)

## Results

- **Accuracy:** 98%
- **Recall on Risky class:** 74% (correctly catches most risky invoices)
- **Precision on Risky class:** 100% (no false alarms in this test set)
- **ROC-AUC:** 0.996

**Top features by importance:** amount discrepancy % and past disputes were the strongest predictors, followed by vendor reliability score and delivery delay.

## Tech Stack

- Python, Pandas, NumPy
- Scikit-learn (RandomForestClassifier)
- Faker (synthetic data generation)
- Streamlit (demo app)

## How to Run

```bash
pip install pandas numpy scikit-learn faker streamlit joblib
python generate_data.py   # creates invoices.csv
python train_model.py     # trains model, saves invoice_risk_model.pkl
streamlit run app.py      # launches interactive demo
```

## Limitations & Next Steps

- Trained on synthetic data — real invoice data would have messier, less clean patterns
- Risk labels here were rule-based (simulating what a human auditor's decisions might look like) rather than from real historical fraud cases
- Next steps: validate against real anonymized invoice data if available, add a freight/cost prediction regression model as a second module, and test statistical significance of feature relationships rather than relying on feature importance alone

## FastAPI Deployment

The model is also deployed as a REST API using **FastAPI** (`api.py`), separate from the Streamlit demo — decoupling the prediction logic from any specific UI, so any frontend (web, mobile, another service) can call it.

### Endpoints
- `GET /` — health message
- `GET /health` — health check (used by monitoring/load balancers in real deployments)
- `POST /predict` — takes invoice details as JSON, returns risk prediction

### Run it
```bash
pip install fastapi uvicorn pydantic
uvicorn api:app --reload
```
Visit `http://127.0.0.1:8000/docs` for the auto-generated Swagger UI to test the API interactively.

### Example request
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "invoice_amount": 15000,
    "expected_amount": 10000,
    "delivery_delay_days": 20,
    "past_disputes": 3,
    "payment_terms_days": 30,
    "vendor_reliability_score": 0.2
  }'
```

### Example response
```json
{
  "is_risky": true,
  "risk_probability": 0.9463,
  "decision": "FLAGGED_FOR_REVIEW",
  "amount_diff_pct": 50.0
}




```

### Why FastAPI over Flask
FastAPI uses Pydantic for automatic request validation (invalid input is rejected with a clear 422 error before the prediction code even runs) and auto-generates interactive Swagger documentation at `/docs` — both save real development time compared to Flask, where this would need to be built manually.

### live link

" https://invoice-risk-flagging-m2dvy763ei4va8klikewft.streamlit.app/ "
