# Loan Approval Algorithmic Recourse

SYDE 411 Project
Devon Kisob, Carter Lee, Lisa Zhao

## Setup

```
pip install -r requirements.txt
python train_models.py --data Loan_approval_data_2025.csv
python run_recourse.py --n 100 --check
```

Data: "Realistic Loan Approval Dataset | US & Canada" (P. Patel, Kaggle, 2025).

## Current stage: approval models

| File                 | Contents                                                                                                                                  |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `recourse/data.py`   | Loads the CSV and builds the feature map shared by both models                                                                            |
| `recourse/models.py` | Logistic regression and a small ReLU network, stored as plain weight arrays for the MIP encoding                                          |
| `train_models.py`    | Trains both models, writes `output/results/model_metrics.json`, `output/results/logistic_coefficients.csv` and `output/models/models.pkl` |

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

| Model                                       | Accuracy | AUC   |
| ------------------------------------------- | -------- | ----- |
| Logistic, 5 raw design variables (proposal) | 0.781    | 0.859 |
| Logistic, full feature map                  | 0.863    | 0.937 |
| ReLU net (16, 8)                            | 0.907    | 0.973 |

## Recourse: branch and bound

| File                          | Contents                                                                                                                                                                                                              |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `optimization/bbm.py`         | LP-based branch and bound for 0-1 MILPs (LP relaxations with `scipy.optimize.linprog`), plus `solve_reference` with `scipy.optimize.milp` to check it                                                                 |
| `optimization/formulation.py` | Log-percentile cost, candidate grid, and the MILP for one applicant and either model (big-M encoding for the ReLU net)                                                                                                |
| `run_recourse.py`             | Solves a sample of test applicants denied by both models. Each run writes to its own folder `output/results/run_<date>_<time>_<models>/`: `recourse_<model>.csv`, `recourse_summary.json` and `recourse_history.json` |

Each design variable takes one value from a candidate grid (one per percentile point), in its
allowed direction and inside the training range. Binary `v_jk` picks candidate k of variable j.
The objective is the total log-percentile shift; the constraint is `logit >= 1e-4`. Branch and
bound gives the global optimum on that grid, or proves that no change in the grid gets the
applicant approved.

Options: `--n` (applicants to solve; 3846 = all denied by both models), `--models logistic
relu_net`, `--time-limit` (seconds per applicant, default 120), `--check` (also solve with
`scipy.optimize.milp` and compare).

## Comparison: multistart SLSQP

| File                         | Contents                                                                                                                                                                                       |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `optimization/continuous.py` | Continuous version of the problem: PCHIP-smoothed CDF cost, SLSQP from many starts, and rounding back onto the candidate grid                                                                   |
| `run_slsqp.py`               | Runs SLSQP on a sample of denied applicants and compares each result with the proven optimum from `scipy.optimize.milp`. Writes `output/results/slsqp_<date>_<time>/`: `slsqp_starts_<model>.csv`, `slsqp_applicants_<model>.csv` and `slsqp_summary.json` |

```
python run_slsqp.py --n 200 --workers 8
python plot_slsqp.py        # figures from the latest run -> output/figures/slsqp/
```

Each variable moves continuously from its current value toward its training bound. Start 0 is
the applicant's current values; the others are random. Each SLSQP result is mapped to the
cheapest approved grid point among the candidates bracketing it and re-scored with the exact
cost and the true model, so it can be compared directly with the optimum. Uses the same
applicants as `run_recourse.py` with the same `--n`.

Options: `--n`, `--models`, `--starts` (default 30), `--time-limit` (seconds per `milp` solve,
default 120), `--workers` (parallel processes).
