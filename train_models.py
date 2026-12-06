"""Train the logistic regression and ReLU network approval models

    python train_models.py --data Loan_approval_data_2025.csv
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from recourse.data import DESIGN_TRANSFORMS, DESIGN_VARS, LABEL, FeatureMap, load_data, split
from recourse.models import evaluate, train_logistic, train_relu_net


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Loan_approval_data_2025.csv")
    p.add_argument("--out", default="output")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, nargs="+", default=[16, 8])
    p.add_argument("--alpha", type=float, default=1e-2, help="L2 penalty of the ReLU net")
    return p.parse_args()


def main():
    a = parse()
    os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "results"), exist_ok=True)

    df = load_data(a.data)
    tr, te = split(df, seed=a.seed)
    y = df[LABEL].to_numpy()
    fmap = FeatureMap().fit(df.iloc[tr])
    Ztr, Zte = fmap.transform(df.iloc[tr]), fmap.transform(df.iloc[te])

    # Proposal model (5 raw design variables only), kept as a reference point
    sc = StandardScaler().fit(df.iloc[tr][DESIGN_VARS].to_numpy(float))
    base = train_logistic(sc.transform(df.iloc[tr][DESIGN_VARS].to_numpy(float)), y[tr])
    base.metrics = evaluate(base, sc.transform(df.iloc[te][DESIGN_VARS].to_numpy(float)), y[te])

    lr = train_logistic(Ztr, y[tr])
    lr.metrics = evaluate(lr, Zte, y[te])
    net = train_relu_net(Ztr, y[tr], hidden=tuple(a.hidden), alpha=a.alpha, seed=a.seed)
    net.metrics.update(evaluate(net, Zte, y[te]))

    # Exact candidate reduction for the linear model requires g to be monotone in each design variable
    monotone = {v: bool(len({np.sign(lr.w[i]) for i in fmap.design_cols[v]}) == 1)
                for v in DESIGN_VARS}
    lr.metrics["monotone_in_design_vars"] = monotone

    deny_lr, deny_net = lr.logit(Zte) < 0, net.logit(Zte) < 0
    summary = {
        "n_train": int(len(tr)), "n_test": int(len(te)), "n_model_inputs": len(fmap.columns),
        "approval_rate_data": float(y.mean()),
        "baseline_logistic_5_raw": base.metrics,
        "logistic": lr.metrics,
        "relu_net": {"hidden": net.hidden_sizes, "alpha": a.alpha, **net.metrics},
        "test_denied": {"logistic": int(deny_lr.sum()), "relu_net": int(deny_net.sum()),
                        "both": int((deny_lr & deny_net).sum())},
    }

    with open(os.path.join(a.out, "results", "model_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame({"column": fmap.columns, "logistic_coef_std": lr.w}).to_csv(
        os.path.join(a.out, "results", "logistic_coefficients.csv"), index=False)
    with open(os.path.join(a.out, "models", "models.pkl"), "wb") as f:
        pickle.dump({"feature_map": fmap, "logistic": lr, "relu_net": net,
                     "train_idx": tr, "test_idx": te, "seed": a.seed}, f)

    print(f"{len(fmap.columns)} model inputs, {len(tr)} train / {len(te)} test")
    print(f"{'model':28s} {'acc':>7s} {'auc':>7s} {'denied':>7s}")
    for name, m in [("logistic, 5 raw", base.metrics), ("logistic, full", lr.metrics),
                    (f"ReLU net {net.hidden_sizes}", net.metrics)]:
        print(f"{name:28s} {m['accuracy']:7.4f} {m['auc']:7.4f} {m['denial_rate']:7.3f}")
    print("logistic monotone in each design variable:", monotone)
    print("design-variable coefficients (standardized):")
    for v in DESIGN_VARS:
        print("  ", v, {t: round(float(lr.w[i]), 3)
                        for t, i in zip(DESIGN_TRANSFORMS[v], fmap.design_cols[v])})
    print("denied test applicants:", summary["test_denied"])


if __name__ == "__main__":
    main()
