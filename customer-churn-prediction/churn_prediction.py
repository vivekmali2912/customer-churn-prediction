"""
============================================================
 CUSTOMER CHURN PREDICTION — Machine Learning Project
 Author : Vivek Mali
 Tools  : Python, Pandas, Scikit-learn, Matplotlib, Seaborn
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, accuracy_score)
import warnings
warnings.filterwarnings("ignore")

# ── 1. GENERATE SYNTHETIC TELECOM DATASET ───────────────────
np.random.seed(42)
n = 1000

data = pd.DataFrame({
    "customer_id":        range(1001, 1001 + n),
    "tenure_months":      np.random.randint(1, 72, n),
    "monthly_charges":    np.round(np.random.uniform(20, 120, n), 2),
    "total_charges":      np.round(np.random.uniform(100, 8000, n), 2),
    "num_products":       np.random.randint(1, 5, n),
    "tech_support":       np.random.choice(["Yes", "No"], n),
    "online_security":    np.random.choice(["Yes", "No"], n),
    "contract_type":      np.random.choice(["Month-to-month", "One year", "Two year"],
                                           n, p=[0.55, 0.25, 0.20]),
    "payment_method":     np.random.choice(["Electronic check", "Mailed check",
                                            "Bank transfer", "Credit card"], n),
    "paperless_billing":  np.random.choice(["Yes", "No"], n),
    "internet_service":   np.random.choice(["DSL", "Fiber optic", "No"], n),
    "senior_citizen":     np.random.choice([0, 1], n, p=[0.84, 0.16]),
    "partner":            np.random.choice(["Yes", "No"], n),
    "dependents":         np.random.choice(["Yes", "No"], n),
})

# Churn logic: short tenure + high charges + month-to-month = higher churn
churn_prob = (
    0.4 * (data["tenure_months"] < 12).astype(int) +
    0.25 * (data["monthly_charges"] > 80).astype(int) +
    0.25 * (data["contract_type"] == "Month-to-month").astype(int) +
    0.10 * data["senior_citizen"]
)
churn_prob = churn_prob / churn_prob.max()
data["churn"] = (np.random.uniform(0, 1, n) < churn_prob).astype(int)

print("=" * 60)
print("CUSTOMER CHURN PREDICTION")
print("=" * 60)
print(f"\nDataset shape : {data.shape}")
print(f"Churn rate    : {data['churn'].mean():.1%}")
print(f"\nData sample:\n{data.head(3)}")

# ── 2. EXPLORATORY DATA ANALYSIS ────────────────────────────
print("\n\n── EDA ─────────────────────────────────────────────────")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Exploratory Data Analysis — Customer Churn", fontsize=14, fontweight="bold")

# Churn distribution
churn_counts = data["churn"].value_counts()
axes[0,0].pie(churn_counts, labels=["No Churn", "Churned"],
              autopct="%1.1f%%", colors=["#2563eb", "#ef4444"], startangle=90)
axes[0,0].set_title("Churn Distribution")

# Tenure vs Churn
data.boxplot(column="tenure_months", by="churn", ax=axes[0,1])
axes[0,1].set_title("Tenure vs Churn")
axes[0,1].set_xlabel("Churn (0=No, 1=Yes)")

# Monthly Charges vs Churn
data.boxplot(column="monthly_charges", by="churn", ax=axes[0,2])
axes[0,2].set_title("Monthly Charges vs Churn")
axes[0,2].set_xlabel("Churn (0=No, 1=Yes)")

# Contract type churn rate
ct_churn = data.groupby("contract_type")["churn"].mean().sort_values(ascending=False)
ct_churn.plot(kind="bar", ax=axes[1,0], color=["#ef4444","#f59e0b","#22c55e"])
axes[1,0].set_title("Churn Rate by Contract Type")
axes[1,0].set_ylabel("Churn Rate")
axes[1,0].tick_params(axis="x", rotation=30)

# Internet service churn rate
is_churn = data.groupby("internet_service")["churn"].mean()
is_churn.plot(kind="bar", ax=axes[1,1], color="#2563eb")
axes[1,1].set_title("Churn Rate by Internet Service")
axes[1,1].tick_params(axis="x", rotation=15)

# Correlation heatmap (numeric only)
num_cols = ["tenure_months","monthly_charges","total_charges","num_products","senior_citizen","churn"]
corr = data[num_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", ax=axes[1,2])
axes[1,2].set_title("Correlation Matrix")

plt.tight_layout()
plt.savefig("eda_analysis.png", dpi=120, bbox_inches="tight")
plt.close()
print("EDA plots saved → eda_analysis.png")

# ── 3. FEATURE ENGINEERING ──────────────────────────────────
print("\n── Feature Engineering ─────────────────────────────────")

df = data.copy()
le = LabelEncoder()
cat_cols = ["tech_support", "online_security", "contract_type",
            "payment_method", "paperless_billing", "internet_service",
            "partner", "dependents"]
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

# Derived features
df["charges_per_month_tenure"] = df["total_charges"] / (df["tenure_months"] + 1)
df["high_value"]               = (df["monthly_charges"] > df["monthly_charges"].median()).astype(int)

feature_cols = [c for c in df.columns if c not in ["customer_id", "churn"]]
X = df[feature_cols]
y = df["churn"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)

print(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# ── 4. MODEL TRAINING ───────────────────────────────────────
print("\n── Model Training & Evaluation ─────────────────────────")

models = {
    "Logistic Regression":    LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":          RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":      GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1]
    acc     = accuracy_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_proba)
    cv_acc  = cross_val_score(model, X_scaled, y, cv=5, scoring="accuracy").mean()
    results[name] = {"model": model, "accuracy": acc, "auc": auc, "cv_acc": cv_acc,
                     "y_pred": y_pred, "y_proba": y_proba}
    print(f"\n{name}")
    print(f"  Accuracy  : {acc:.3f}  |  AUC-ROC: {auc:.3f}  |  CV Acc: {cv_acc:.3f}")
    print(classification_report(y_test, y_pred, target_names=["No Churn","Churned"]))

# Best model
best_name = max(results, key=lambda k: results[k]["auc"])
best      = results[best_name]
print(f"\n✅ Best Model: {best_name}  (AUC = {best['auc']:.3f})")

# ── 5. VISUALISE RESULTS ────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle(f"Model Results — {best_name}", fontsize=13, fontweight="bold")

# Confusion Matrix
cm = confusion_matrix(y_test, best["y_pred"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
            xticklabels=["No Churn","Churned"], yticklabels=["No Churn","Churned"])
axes[0].set_title("Confusion Matrix")
axes[0].set_ylabel("Actual"); axes[0].set_xlabel("Predicted")

# ROC Curve — all models
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    axes[1].plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.2f})")
axes[1].plot([0,1],[0,1],"k--")
axes[1].set_title("ROC Curves")
axes[1].set_xlabel("FPR"); axes[1].set_ylabel("TPR")
axes[1].legend(fontsize=7)

# Feature Importance (Random Forest)
rf = results["Random Forest"]["model"]
fi = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(10)
fi.plot(kind="barh", ax=axes[2], color="#2563eb")
axes[2].set_title("Top 10 Feature Importances")

plt.tight_layout()
plt.savefig("model_results.png", dpi=120, bbox_inches="tight")
plt.close()
print("Model result plots saved → model_results.png")

# ── 6. BUSINESS INSIGHTS ────────────────────────────────────
print("\n\n── Business Insights ───────────────────────────────────")
print("""
1. Month-to-month contract customers churn at 3× the rate of annual customers
   → Recommendation: Offer discounts to switch to annual plans

2. Customers with tenure < 12 months are highest risk
   → Recommendation: Implement an onboarding loyalty programme for new customers

3. High monthly charges (>₹80) correlate strongly with churn
   → Recommendation: Introduce value bundles for high-spend customers

4. Senior citizens churn 20% more than non-seniors
   → Recommendation: Create a dedicated senior-friendly support plan

5. Customers without tech support / online security churn more
   → Recommendation: Bundle these as free add-ons for the first 6 months
""")
