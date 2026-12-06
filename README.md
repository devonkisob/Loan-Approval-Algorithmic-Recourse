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
| `recourse/problem.py` | Percentile candidate grids and log-percentile cost (`ActionSpace`), the recourse MILP for either model in standard form (`build_instance` → `Instance`), and a `scipy.optimize.milp` reference solver |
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

### Recourse MILP (`recourse/problem.py`)

Each design variable can only take values from a candidate grid: its current value plus the
training-data percentiles (1% steps) in the allowed direction. Income, savings and credit score
can only go up; debt and loan amount can only go down. One binary per candidate, exactly one per
variable, and costs are exact at every grid point.

- **Logistic**: one linear approval constraint over the grid binaries (a multiple-choice knapsack).
- **ReLU net**: adds a post-activation `h` and on/off binary `d` per hidden unit, linked by big-M
  constraints whose M values come from interval bounds on each layer. Units that are always on or
  always off for the applicant get `d` fixed through the variable bounds.

```python
space = ActionSpace(df.iloc[train_idx])
inst = build_instance(model, feature_map, df.iloc[i], space)   # optional: max_changes=K, big_m=M
sol = solve_reference(inst)                                    # relax=True for the LP bound
```
