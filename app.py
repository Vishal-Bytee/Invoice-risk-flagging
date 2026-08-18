"""
app.py
------
Simple Streamlit demo: user enters invoice details, model predicts
whether it should be flagged for manual review or auto-approved.
"""

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Invoice Risk Flagging", page_icon="🧾")

model = joblib.load("invoice_risk_model.pkl")

st.title(" Invoice Risk Flagging System")
st.write("Predicts whether an invoice should be flagged for manual review, "
         "based on amount discrepancy, delivery delay, and vendor history.")

col1, col2 = st.columns(2)
with col1:
    expected_amount = st.number_input("Expected Amount ($)", min_value=0.0, value=10000.0)
    invoice_amount = st.number_input("Invoice Amount ($)", min_value=0.0, value=10500.0)
    delivery_delay_days = st.number_input("Delivery Delay (days)", min_value=0, value=3)

with col2:
    past_disputes = st.number_input("Past Disputes with Vendor", min_value=0, value=0)
    payment_terms_days = st.selectbox("Payment Terms (days)", [15, 30, 45, 60], index=1)
    vendor_reliability_score = st.slider("Vendor Reliability Score", 0.0, 1.0, 0.8)

amount_diff_pct = abs(invoice_amount - expected_amount) / expected_amount * 100 if expected_amount else 0

st.metric("Amount Discrepancy", f"{amount_diff_pct:.1f}%")

if st.button("Check Invoice Risk", type="primary"):
    features = pd.DataFrame([{
        "invoice_amount": invoice_amount,
        "expected_amount": expected_amount,
        "amount_diff_pct": amount_diff_pct,
        "delivery_delay_days": delivery_delay_days,
        "past_disputes": past_disputes,
        "payment_terms_days": payment_terms_days,
        "vendor_reliability_score": vendor_reliability_score,
    }])

    prediction = model.predict(features)[0]
    proba = model.predict_proba(features)[0][1]

    if prediction == 1:
        st.error(f"🚩 FLAGGED FOR REVIEW — Risk probability: {proba:.1%}")
    else:
        st.success(f"✅ AUTO-APPROVED — Risk probability: {proba:.1%}")

    st.write("### Why this decision?")
    importance = pd.Series(model.feature_importances_, index=features.columns).sort_values(ascending=False)
    st.bar_chart(importance)
    st.caption("Feature importance shows which factors the model relies on most, "
               "across all its predictions (not just this one invoice).")
