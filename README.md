# Loan Approval Algorithmic Recourse
SYDE 411 Project
Devon Kisob, Carter Lee, Lisa Zhao

## Setup

```
pip install -r requirements.txt
python train_models.py --data Loan_approval_data_2025.csv
```

Data: "Realistic Loan Approval Dataset | US & Canada" (P. Patel, Kaggle, 2025).

## Current stage: approval models

| File | Contents |
|---|---|
| `recourse/data.py` | Loads the CSV and builds the feature map shared by both models |
| `recourse/models.py` | Logistic regression and a small ReLU network, stored as plain weight arrays for the MIP encoding |
| `train_models.py` | Trains both models, writes `output/results/model_metrics.json`, `output/results/logistic_coefficients.csv` and `output/models/models.pkl` |

### Features

- **Design variables** (changed by recourse): annual income, savings, current debt and loan
  amount, each as `raw` and `log1p` columns, plus credit score as `raw`
- **Immutable** (held fixed during recourse): age, years employed, credit history years,
  defaults, delinquencies and derogatory marks, plus `log1p` of the two duration features
- **Categorical** (one-hot, held fixed during recourse): occupation status, product type and loan intent
- **Excluded**: `interest_rate` and `payment_to_income_ratio`, which the lender sets, and
  `debt_to_income_ratio` and `loan_to_income_ratio`, which are exact functions of the
  design variables

Every model column depends on at most one design variable. Because of this, the
multiple-choice binary encoding of each design variable stays exact for both models.
`FeatureMap.design_features` gives the standardized columns for any candidate value.

### Results (seed 0, 40k train / 10k test)

| Model | Accuracy | AUC |
|---|---|---|
| Logistic, 5 raw design variables (proposal) | 0.781 | 0.859 |
| Logistic, full feature map | 0.863 | 0.937 |
| ReLU net (16, 8) | 0.907 | 0.973 |
