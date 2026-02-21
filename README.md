# 🏦 Credit Scoring Model — CodeAlpha ML Internship

> **Task 1:** Predict an individual's creditworthiness using past financial data.

---

## 📁 Project Structure
```
CodeAlpha_CreditScoringModel/
├── credit_scoring_model.py   ← Main pipeline (run this)
├── requirements.txt          ← Dependencies
├── README.md                 ← This file
└── outputs/                  ← Auto-generated on run
    ├── credit_dataset.csv
    ├── eda_overview.png
    ├── model_comparison.png
    ├── roc_curves.png
    ├── confusion_matrices.png
    ├── feature_importance.png
    ├── model_results.csv
    └── best_credit_model.pkl
```

---

## ⚙️ Setup & Run

```bash
# 1. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the model
python credit_scoring_model.py
```

---

## 🔬 What It Does

| Step | Description |
|------|-------------|
| 1. Data Generation | Realistic synthetic dataset (10,000 records) |
| 2. EDA | Class distribution, correlation heatmap, scatter plots |
| 3. Feature Engineering | 6 new derived features (risk index, ratios, etc.) |
| 4. Preprocessing | One-hot encoding, StandardScaler |
| 5. Model Training | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost |
| 6. Evaluation | Accuracy, Precision, Recall, F1-Score, ROC-AUC |
| 7. Hyperparameter Tuning | GridSearchCV with 5-fold cross-validation |
| 8. Visualization | ROC curves, confusion matrices, feature importance |
| 9. Model Export | Saved as `.pkl` via joblib |
| 10. Inference | Single-applicant prediction demo |

---

## 📊 Key Features Used

- Age, Income, Loan Amount, Loan Tenure
- Number of Credit Lines, Late Payments, Inquiries
- Debt-to-Income Ratio, Credit Utilization
- Employment Years, Savings Balance
- Previous Defaults, Credit Score
- Education Level, Employment Status, Marital Status
- **Engineered:** Loan-to-Income Ratio, Risk Index, Financial Health Score, etc.

---

## 🏆 Models & Metrics

All models are evaluated on:
- **Accuracy** — Overall correct predictions
- **Precision** — Of predicted creditworthy, how many actually are
- **Recall** — Of actual creditworthy, how many we caught
- **F1-Score** — Harmonic mean of Precision and Recall
- **ROC-AUC** — Area under the ROC curve (discrimination ability)

---

## 👨‍💻 Author
CodeAlpha ML Internship — Task 1: Credit Scoring Model
