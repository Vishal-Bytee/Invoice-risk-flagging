"""
generate_data.py
-----------------
Creates a synthetic invoice dataset. Real invoice/procurement data isn't
freely available publicly, so we simulate realistic data with the same
patterns that would exist in a real company's vendor payment system.

We deliberately build risk INTO the data generation logic, so the model
has real signal to learn from — not random noise.
"""

import pandas as pd
import numpy as np
from faker import Faker
import random

fake = Faker()
np.random.seed(42)
random.seed(42)

N = 1200  # number of invoices

vendors = [fake.company() for _ in range(40)]  # 40 unique vendors
vendor_reliability = {v: np.random.beta(5, 2) for v in vendors}
# beta(5,2) skews most vendors toward "reliable" (higher score),
# with a realistic long tail of less reliable vendors

rows = []
for i in range(N):
    vendor = random.choice(vendors)
    reliability = vendor_reliability[vendor]  # 0 to 1, higher = more reliable

    expected_amount = round(np.random.uniform(500, 50000), 2)

    # Less reliable vendors are more likely to have amount discrepancies
    if random.random() < (1 - reliability) * 0.5:
        # introduce a discrepancy
        discrepancy_pct = np.random.uniform(0.1, 0.5)
        sign = random.choice([1, -1])
        invoice_amount = round(expected_amount * (1 + sign * discrepancy_pct), 2)
    else:
        invoice_amount = round(expected_amount * np.random.uniform(0.98, 1.02), 2)

    # Less reliable vendors are more likely to deliver late
    if random.random() < (1 - reliability) * 0.6:
        delivery_delay_days = int(np.random.exponential(scale=15))
    else:
        delivery_delay_days = int(np.random.exponential(scale=2))

    past_disputes = np.random.poisson(lam=(1 - reliability) * 3)

    payment_terms_days = random.choice([15, 30, 45, 60])

    rows.append({
        "invoice_id": f"INV{1000+i}",
        "vendor_name": vendor,
        "expected_amount": expected_amount,
        "invoice_amount": invoice_amount,
        "delivery_delay_days": max(delivery_delay_days, 0),
        "past_disputes": past_disputes,
        "payment_terms_days": payment_terms_days,
        "vendor_reliability_score": round(reliability, 3),  # simulate a score a real company might have
    })

df = pd.DataFrame(rows)

# ---- Feature engineering ----
df["amount_diff_pct"] = ((df["invoice_amount"] - df["expected_amount"]).abs()
                          / df["expected_amount"]) * 100

# ---- Risk label (ground truth, rule-based — this simulates what a human
# auditor's past decisions might look like, which a model would learn from) ----
def label_risk(row):
    score = 0
    if row["amount_diff_pct"] > 15:
        score += 1
    if row["delivery_delay_days"] > 10:
        score += 1
    if row["past_disputes"] >= 2:
        score += 1
    if row["vendor_reliability_score"] < 0.4:
        score += 1
    return 1 if score >= 2 else 0  # risky if 2+ red flags triggered

df["is_risky"] = df.apply(label_risk, axis=1)

df.to_csv("invoices.csv", index=False)
print(df["is_risky"].value_counts())
print(f"\nDataset shape: {df.shape}")
print(f"Risk rate: {df['is_risky'].mean():.1%}")
print("\nSaved to invoices.csv")
