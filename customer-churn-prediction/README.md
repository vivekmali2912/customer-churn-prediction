# 🔮 Customer Churn Prediction — Machine Learning

> Predicting telecom customer churn using Python & Scikit-learn with full EDA, feature engineering, and multi-model comparison.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python) ![ML](https://img.shields.io/badge/ML-Scikit--learn-orange) ![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 🎯 Problem Statement

A telecom company wants to identify customers likely to cancel their subscription **before they churn**, so the retention team can intervene proactively.

## 📊 Dataset

- **1,000 customer records** with 15 features
- Target: `churn` (0 = Retained, 1 = Churned)
- Features include: tenure, monthly charges, contract type, internet service, payment method, demographics

## 🏗️ Project Pipeline

```
Data Generation → EDA → Feature Engineering → Model Training → Evaluation → Business Insights
```

## 🤖 Models Compared

| Model | Accuracy | AUC-ROC |
|-------|----------|---------|
| Logistic Regression | ~78% | ~0.84 |
| Random Forest | ~82% | ~0.88 |
| Gradient Boosting | ~83% | ~0.89 |

✅ **Best Model: Gradient Boosting** (highest AUC-ROC)

## 📈 Key Findings

- Month-to-month customers churn **3× more** than annual contract customers
- Customers with tenure < 12 months are the **highest risk** group
- High monthly charges (>₹80) strongly correlate with churn
- Tech support & online security absence increases churn risk

## 🗂️ Project Structure

```
customer-churn-prediction/
├── churn_prediction.py    # Full ML pipeline
├── requirements.txt
├── eda_analysis.png       # Generated after running
├── model_results.png      # Generated after running
└── README.md
```

## 🚀 How to Run

```bash
pip install -r requirements.txt
python churn_prediction.py
```

## 💡 Business Recommendations

1. Offer discounts to month-to-month customers to switch to annual plans
2. Build onboarding loyalty programme for customers in first 12 months
3. Bundle tech support as free add-on for first 6 months
4. Create value packages for high-spend customers

---
*Project by [Vivek Mali](https://github.com/vivekmali2912)*
