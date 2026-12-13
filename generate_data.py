"""Generate synthetic telecom customer churn data.

Synthetic data only — no real customer records. Churn is generated from a
known logistic model so the drivers are recoverable, but the numbers are
invented and must not be treated as real-world churn rates.

Run:  python generate_data.py
Writes: data/customers.csv  (5,000 rows)
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N = 5_000
OUT = Path(__file__).resolve().parent / "data" / "customers.csv"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    tenure = RNG.integers(1, 73, size=N)
    senior = RNG.binomial(1, 0.16, size=N)
    partner = RNG.binomial(1, 0.48, size=N)
    dependents = RNG.binomial(1, 0.30, size=N)

    internet = RNG.choice(
        ["DSL", "Fiber optic", "No"], size=N, p=[0.35, 0.44, 0.21]
    )
    contract = RNG.choice(
        ["Month-to-month", "One year", "Two year"],
        size=N,
        p=[0.55, 0.25, 0.20],
    )
    payment = RNG.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)",
         "Credit card (automatic)"],
        size=N,
        p=[0.34, 0.19, 0.22, 0.25],
    )

    # Monthly charges depend on the internet service.
    base_charge = np.where(
        internet == "Fiber optic", 85.0,
        np.where(internet == "DSL", 55.0, 25.0),
    )
    monthly_charges = np.round(
        np.clip(base_charge + RNG.normal(0, 10, size=N), 18, 120), 2
    )
    total_charges = np.round(monthly_charges * tenure
                             + RNG.normal(0, 50, size=N), 2)

    def yes_no(p, no_service_mask=None):
        out = np.where(RNG.random(N) < p, "Yes", "No")
        if no_service_mask is not None:
            out = np.where(no_service_mask, "No internet service", out)
        return out

    no_internet = internet == "No"
    online_security = yes_no(0.35, no_internet)
    online_backup = yes_no(0.35, no_internet)
    device_protection = yes_no(0.35, no_internet)
    tech_support = yes_no(0.30, no_internet)
    streaming_tv = yes_no(0.45, no_internet)
    streaming_movies = yes_no(0.45, no_internet)
    phone_service = np.where(RNG.random(N) < 0.90, "Yes", "No")
    multiple_lines = np.where(
        phone_service == "No", "No phone service",
        np.where(RNG.random(N) < 0.45, "Yes", "No"),
    )

    # Churn probability: month-to-month contracts, fiber, high charges and
    # short tenure raise it; tech support / online security lower it.
    logit = (
        -1.9
        + 1.4 * (contract == "Month-to-month")
        + 0.5 * (contract == "One year")
        + 0.9 * (internet == "Fiber optic")
        - 0.03 * tenure
        + 0.015 * (monthly_charges - 65)
        + 0.5 * (payment == "Electronic check")
        - 0.6 * (tech_support == "Yes")
        - 0.4 * (online_security == "Yes")
        + 0.3 * senior
        + RNG.normal(0, 0.5, size=N)
    )
    churn = RNG.random(N) < sigmoid(logit)

    df = pd.DataFrame({
        "customer_id": [f"CUST-{i:05d}" for i in range(1, N + 1)],
        "senior_citizen": senior,
        "partner": np.where(partner == 1, "Yes", "No"),
        "dependents": np.where(dependents == 1, "Yes", "No"),
        "tenure_months": tenure,
        "phone_service": phone_service,
        "multiple_lines": multiple_lines,
        "internet_service": internet,
        "online_security": online_security,
        "online_backup": online_backup,
        "device_protection": device_protection,
        "tech_support": tech_support,
        "streaming_tv": streaming_tv,
        "streaming_movies": streaming_movies,
        "contract": contract,
        "payment_method": payment,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "churn": np.where(churn, "Yes", "No"),
    })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {OUT} ({len(df):,} rows)")
    print(f"Churn rate: {df['churn'].eq('Yes').mean():.3f}")
    print(f"Churn by contract:\n{df.groupby('contract')['churn'].apply(lambda s: (s == 'Yes').mean()).round(3)}")


if __name__ == "__main__":
    main()
