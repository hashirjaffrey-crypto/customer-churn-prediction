"""Customer churn prediction: EDA + model comparison.

Models: Logistic Regression vs Random Forest vs Gradient Boosting.
Metrics: accuracy, precision, recall, F1, ROC-AUC (test set, 20% hold-out).

Run from the project root:
    python generate_data.py   # creates data/customers.csv
    python analyze.py

Outputs: figures/roc_curves.png, figures/feature_importance.png,
         results/metrics.csv
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "customers.csv"
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)


def main():
    df = pd.read_csv(DATA)
    print(f"Rows: {len(df):,}, columns: {len(df.columns)}")
    print(f"Overall churn rate: {df['churn'].eq('Yes').mean():.3f}")
    print("\nChurn rate by contract:")
    print(df.groupby("contract")["churn"]
          .apply(lambda s: (s == "Yes").mean()).round(3))
    print("\nChurn rate by internet service:")
    print(df.groupby("internet_service")["churn"]
          .apply(lambda s: (s == "Yes").mean()).round(3))
    print("\nMean tenure, churned vs stayed:")
    print(df.groupby("churn")["tenure_months"].mean().round(1))
    print("\nMean monthly charges, churned vs stayed:")
    print(df.groupby("churn")["monthly_charges"].mean().round(2))

    X = df.drop(columns=["customer_id", "churn"])
    y = (df["churn"] == "Yes").astype(int)

    num_cols = ["senior_citizen", "tenure_months", "monthly_charges",
                "total_charges"]
    cat_cols = [c for c in X.columns if c not in num_cols]

    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    rows = []
    roc_data = {}
    for name, model in models.items():
        pipe = Pipeline([("pre", pre), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "model": name,
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred), 4),
            "recall": round(recall_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4),
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
        })
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_data[name] = (fpr, tpr)
        print(f"\n{name} confusion matrix (rows=actual, cols=predicted):")
        print(confusion_matrix(y_test, pred))

    metrics = pd.DataFrame(rows).set_index("model")
    print("\n=== Test-set metrics ===")
    print(metrics)
    metrics.to_csv(RES / "metrics.csv")

    # ROC curves
    plt.figure(figsize=(7, 5))
    for name, (fpr, tpr) in roc_data.items():
        auc = metrics.loc[name, "roc_auc"]
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves — churn prediction (test set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "roc_curves.png", dpi=120)
    plt.close()

    # Feature importance from the Random Forest (one-hot feature names).
    rf_pipe = Pipeline([("pre", pre),
                        ("model", RandomForestClassifier(
                            n_estimators=300, random_state=42, n_jobs=-1))])
    rf_pipe.fit(X_train, y_train)
    feature_names = rf_pipe.named_steps["pre"].get_feature_names_out()
    importances = rf_pipe.named_steps["model"].feature_importances_
    imp = (pd.Series(importances, index=feature_names)
           .sort_values(ascending=False).head(10))
    print("\nTop 10 features by Random Forest importance:")
    print(imp.round(4))

    plt.figure(figsize=(8, 5))
    imp.sort_values().plot.barh()
    plt.xlabel("Importance")
    plt.title("Top 10 features — Random Forest")
    plt.tight_layout()
    plt.savefig(FIG / "feature_importance.png", dpi=120)
    plt.close()
    print("\nSaved figures to figures/ and metrics to results/metrics.csv")


if __name__ == "__main__":
    main()
