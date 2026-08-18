"""
train_model.py
---------------
Trains a Random Forest classifier to flag risky invoices.

Why Random Forest?
- Tabular, structured data (not images/text) -> tree-based models
  typically outperform neural nets here with less data and less tuning.
- Handles non-linear relationships between features without needing
  manual interaction terms.
- Gives feature importance out of the box, which is valuable for
  explaining WHY an invoice was flagged (important for a finance use case
  where "black box" decisions aren't acceptable).
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib

df = pd.read_csv("invoices.csv")

FEATURES = [
    "invoice_amount",
    "expected_amount",
    "amount_diff_pct",
    "delivery_delay_days",
    "past_disputes",
    "payment_terms_days",
    "vendor_reliability_score",
]
TARGET = "is_risky"

X = df[FEATURES]
y = df[TARGET]

# stratify=y keeps the same risky/safe ratio in both train and test sets —
# important because the classes are imbalanced (~8% risky)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    class_weight="balanced",  # compensates for the imbalanced classes
    random_state=42,
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=["Safe", "Risky"]))

print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))

print(f"\nROC-AUC Score: {roc_auc_score(y_test, y_proba):.3f}")

print("\n=== Feature Importance ===")
importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print(importance)

joblib.dump(model, "invoice_risk_model.pkl")
print("\nModel saved to invoice_risk_model.pkl")
