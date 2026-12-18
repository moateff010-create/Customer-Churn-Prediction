# Customer Churn Prediction (Telco)

Predicting which telecom customers are likely to leave, using **XGBoost**, **SMOTENC** for class imbalance, and **SHAP** for model explainability.

## Overview

Customer churn is expensive: keeping an existing customer costs far less than acquiring a new one. This project explores the IBM Telco customer dataset, engineers a few useful features, and trains a gradient-boosted model evaluated with stratified 5-fold cross-validation.

## Dataset

- **Source:** IBM Telco Customer Churn dataset (`Telco_customer_churn.xlsx`)
- **Size:** 7,043 customers
- **Target:** `Churn Value` (1 = churned, 0 = stayed)
- **Class balance:** 5,174 stayed vs 1,869 churned (about 26.5% churn)

## Project Pipeline

1. **Exploratory Data Analysis**
   - Missing values, duplicates, and class distribution
   - Churn rate by contract type, tenure group, monthly charges group, and payment method
   - Box plots for tenure and monthly charges versus churn
2. **Feature Engineering**
   - `Tenure Group`: 0-12, 13-24, 25-48, 49-72 months
   - `Monthly Group`: quartiles of monthly charges
   - `Avg Monthly Spend`: total charges divided by tenure
   - `Is_New_Customer`: tenure of 12 months or less
   - `Num_Support_Services`: count of Online Security, Online Backup, Device Protection, and Tech Support
3. **Data Leakage Prevention**
   - Dropped `Churn Score`, `Churn Reason`, and `Churn Label`, since they reveal the outcome
   - Dropped identifiers and location columns: `CustomerID`, `City`, `Zip Code`, `Lat Long`
4. **Preprocessing**
   - Numeric-looking text columns (such as `Total Charges`) converted to numbers
   - Missing numeric values filled with the median
   - Categorical columns encoded as integer codes for SMOTENC, then restored to pandas `category` for XGBoost
5. **Modeling**
   - `StratifiedKFold` with 5 splits
   - `SMOTENC` applied **only on the training folds**, so synthetic samples never leak into validation
   - `XGBClassifier` with native categorical support (`enable_categorical=True`)
6. **Explainability**
   - SHAP `TreeExplainer` and summary plot to show the most influential features

## Model Configuration

| Parameter | Value |
|---|---|
| `n_estimators` | 1000 |
| `learning_rate` | 0.05 |
| `max_depth` | 7 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |
| `tree_method` | hist |
| `early_stopping_rounds` | 300 |
| `eval_metric` | auc |

## Results (5-fold out-of-fold predictions, threshold = 0.5)

| Metric | Value |
|---|---|
| Accuracy | 0.80 |
| Precision (churn) | 0.61 |
| Recall (churn) | 0.70 |
| F1-score (churn) | 0.65 |
| ROC-AUC | _add your Overall AUC here_ |

**Confusion matrix**

|  | Predicted: Stay | Predicted: Churn |
|---|---|---|
| **Actual: Stay** | 4327 | 847 |
| **Actual: Churn** | 560 | 1309 |

The model catches about 70% of customers who actually churn, which is the group a retention campaign cares about most.

## Getting Started

### Requirements

```bash
pip install pandas numpy matplotlib openpyxl scikit-learn imbalanced-learn xgboost shap
```

### Run

1. Place `Telco_customer_churn.xlsx` somewhere on your machine.
2. Update the path at the top of `customer_churn.py`:

```python
df = pd.read_excel(r"D:/datasets/Telco_customer_churn.xlsx")
```

3. Run the script:

```bash
python customer_churn.py
```

## Project Structure

```
.
├── customer_churn.py   # EDA, feature engineering, training, evaluation, SHAP
└── README.md
```

## Notes and Possible Improvements

- The validation fold is used as the `eval_set` for early stopping, so reported scores can be slightly optimistic. A separate hold-out set would give a stricter estimate.
- Tune the decision threshold (for example using the precision-recall curve) based on the cost of a lost customer versus the cost of a retention offer.
- Try `scale_pos_weight` instead of SMOTENC, and a smaller `max_depth` to reduce overfitting on a dataset of this size.

## Tech Stack

Python, pandas, NumPy, Matplotlib, scikit-learn, imbalanced-learn, XGBoost, SHAP
