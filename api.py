"""
api.py
-------
FastAPI deployment of the invoice risk model.

This exposes the trained model as a REST API — decoupled from any UI,
so any frontend (web, mobile, another service) could call it.

Run with:
    uvicorn api:app --reload

Then visit http://127.0.0.1:8000/docs for the auto-generated Swagger UI.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd

app = FastAPI(
    title="Invoice Risk Flagging API",
    description="Predicts whether an invoice should be flagged for manual review.",
    version="1.0.0",
)

# Load model once at startup, not per-request — loading from disk on every
# request would add unnecessary latency.
model = joblib.load("invoice_risk_model.pkl")

FEATURE_ORDER = [
    "invoice_amount",
    "expected_amount",
    "amount_diff_pct",
    "delivery_delay_days",
    "past_disputes",
    "payment_terms_days",
    "vendor_reliability_score",
]


class InvoiceRequest(BaseModel):
    """
    Defines the expected request body shape. FastAPI + Pydantic
    automatically validate incoming JSON against this — e.g. if
    invoice_amount is missing or the wrong type, the API returns a
    422 error automatically, before our code even runs.
    """
    invoice_amount: float = Field(..., gt=0, example=10500.0)
    expected_amount: float = Field(..., gt=0, example=10000.0)
    delivery_delay_days: int = Field(..., ge=0, example=3)
    past_disputes: int = Field(..., ge=0, example=0)
    payment_terms_days: int = Field(..., example=30)
    vendor_reliability_score: float = Field(..., ge=0, le=1, example=0.8)


class InvoiceResponse(BaseModel):
    is_risky: bool
    risk_probability: float
    decision: str
    amount_diff_pct: float


@app.get("/")
def root():
    return {"message": "Invoice Risk Flagging API is running. See /docs for usage."}


@app.get("/health")
def health_check():
    """Basic health check endpoint — common in real deployments so
    monitoring tools / load balancers can verify the service is alive."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=InvoiceResponse)
def predict_risk(invoice: InvoiceRequest):
    """
    Takes invoice details, returns a risk prediction.
    """
    try:
        amount_diff_pct = (
            abs(invoice.invoice_amount - invoice.expected_amount)
            / invoice.expected_amount
            * 100
        )

        features = pd.DataFrame([{
            "invoice_amount": invoice.invoice_amount,
            "expected_amount": invoice.expected_amount,
            "amount_diff_pct": amount_diff_pct,
            "delivery_delay_days": invoice.delivery_delay_days,
            "past_disputes": invoice.past_disputes,
            "payment_terms_days": invoice.payment_terms_days,
            "vendor_reliability_score": invoice.vendor_reliability_score,
        }])[FEATURE_ORDER]

        prediction = int(model.predict(features)[0])
        proba = float(model.predict_proba(features)[0][1])

        return InvoiceResponse(
            is_risky=bool(prediction),
            risk_probability=round(proba, 4),
            decision="FLAGGED_FOR_REVIEW" if prediction == 1 else "AUTO_APPROVED",
            amount_diff_pct=round(amount_diff_pct, 2),
        )
    except Exception as e:
        # In a real deployment, you'd log this properly rather than
        # exposing raw error details to the client.
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
