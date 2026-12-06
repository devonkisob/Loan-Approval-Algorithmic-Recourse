"""
Minimum-cost recourse with branch and bound for applicants denied by logistic regression and ReLU models.
There are a total of 3846 denied applicants from the model.

    python run_recourse.py --n 3846 --models logistic
    python run_recourse.py --n 3846 --models relu_net

Returns:
    A folder with the timestamp and model name containing:
    recourse_<model>.csv     one row per applicant: status, cost, changes, nodes, time, ...
    recourse_summary.json    totals per model and the settings used
    recourse_history.json    records how each BBM search converged
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd

from optimization.bbm import branch_and_bound, solve_reference
from optimization.formulation import CostPenalty, Conversion
from recourse.data import DESIGN_VARS, load_data

SEED = 0


def parse():
    """Command line arguments for running the script."""
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Loan_approval_data_2025.csv")
    p.add_argument("--out", default="output")
    p.add_argument(
        "--n",
        type=int,
        default=100,
        help="applicants sampled from those both models deny",
    )
    p.add_argument("--models", nargs="+", default=["logistic", "relu_net"])
    p.add_argument(
        "--time-limit", type=float, default=120.0, help="seconds per applicant"
    )  # needed to ensure ReLU does not run for a super long time
    p.add_argument(
        "--check",
        action="store_true",
        help="also solve with scipy.optimize.milp and compare",
    )
    return p.parse_args()


def solve_one(problem: Conversion, check: bool, time_limit: float):
    """Solve one applicant with branch and bound -> (one CSV row, convergence history)."""
    p = problem.milp()

    # warm start: cheapest single-variable change as a full MILP vector, or None if there is none
    warm_start = problem.warm_start()  # (choice, cost) or None
    inc = None if warm_start is None else (problem.encode(warm_start[0]), warm_start[1])

    # return the BBM result
    result = branch_and_bound(p, incumbent=inc, time_limit=time_limit)

    row = {
        "status": result.status,
        "cost": result.obj,
        "gap": result.gap,
        "nodes": result.nodes,
        "seconds": result.seconds,
        "root_lp_bound": result.root_bound,
        "warm_start_cost": np.nan if warm_start is None else warm_start[1],
    }
    for v in DESIGN_VARS:
        row[f"{v}_before"] = problem.x0[v]

    if result.x is not None:  # turn the 0-1 answer back into applicant values
        choice = problem.decode(result.x)
        values = problem.values(choice)
        row["approved_by_model"] = problem.check(choice)
        for v in DESIGN_VARS:
            row[f"{v}_after"] = values[v]

    if check:  # same MILP solved by scipy
        status, cost = solve_reference(p, time_limit)
        row["milp_status"], row["milp_cost"] = status, cost
        row["matches_milp"] = status == result.status and (
            status == "infeasible"
            or abs(cost - result.obj) <= 1e-6 * max(1.0, abs(cost))
        )

    return row, result.history


def summarize(out: pd.DataFrame, check: bool) -> dict:
    """Totals for one model, for the report. Solution statistics use only optimal rows;
    effort statistics (nodes, time) use every applicant."""
    solved = out[out.status == "optimal"]
    # summary report of the outcomes
    summary = {
        "applicants": len(out),
        "status": out.status.value_counts().to_dict(),  # optimal / infeasible / limit
        # effort
        "nodes_median": float(out.nodes.median()),
        "nodes_max": int(out.nodes.max()),
        "seconds_median": float(out.seconds.median()),
        "seconds_max": float(out.seconds.max()),
        "seconds_total": float(out.seconds.sum()),
        # largest optimality gap left by a time-limited run (0 if every run finished)
        "gap_max": (
            float(out.loc[out.status == "limit", "gap"].max())
            if (out.status == "limit").any()
            else 0.0
        ),
        # initial guess
        "warm_start_found": int(out.warm_start_cost.notna().sum()),
    }
    if len(solved):
        changed = {
            v: solved[f"{v}_after"] != solved[f"{v}_before"] for v in DESIGN_VARS
        }
        summary.update(
            {
                # solutions
                "cost_median": float(solved.cost.median()),
                "cost_mean": float(solved.cost.mean()),
                "n_changed_mean": float(sum(changed.values()).mean()),
                "changed_vars": {v: int(c.sum()) for v, c in changed.items()},
                "all_solutions_approved": bool(solved.approved_by_model.all()),
                # strength of the LP relaxation: how far the root bound is below the optimum
                "root_gap_median": float(
                    ((solved.cost - solved.root_lp_bound) / solved.cost).median()
                ),
                "warm_start_was_optimal": int(
                    np.isclose(solved.warm_start_cost, solved.cost).sum()
                ),
            }
        )
    if check:
        summary["matches_milp"] = int(out.matches_milp.sum())
    return summary


def main():
    a = parse()
    run_id = datetime.now().strftime("%Y%m%d_%H%M")
    # model names in the folder name: two runs started in the same minute don't share a folder
    results_dir = os.path.join(a.out, "results", f"run_{run_id}_{'_'.join(a.models)}")
    os.makedirs(results_dir, exist_ok=True)
    print(f"writing to {results_dir}")

    with open(os.path.join(a.out, "models", "models.pkl"), "rb") as f:
        saved = pickle.load(f)
    fmap = saved["feature_map"]
    df = load_data(a.data)
    train, test = df.iloc[saved["train_idx"]], df.iloc[saved["test_idx"]]
    cost = CostPenalty(train)

    # the same applicants for both models: test rows denied by both
    Z = fmap.transform(test)
    denied = test[(saved["logistic"].logit(Z) < 0) & (saved["relu_net"].logit(Z) < 0)]
    rng = np.random.default_rng(SEED)
    sample = rng.choice(
        denied.index.to_numpy(), size=min(a.n, len(denied)), replace=False
    )
    print(f"{len(denied)} test applicants denied by both models, solving {len(sample)}")

    histories = {}
    summary = {
        "settings": {
            "models": a.models,
            "n_applicants": len(sample),
            "seed": SEED,
            "time_limit": a.time_limit,
            "check": a.check,
        },
        "n_denied_by_both": int(len(denied)),
        "models": {},
    }
    for name in a.models:
        rows = []
        for t, i in enumerate(sample, 1):
            problem = Conversion(saved[name], fmap, cost, df.loc[[i]])
            row, history = solve_one(problem, a.check, a.time_limit)
            rows.append({"applicant": int(i), **row})
            histories[f"{name}/{int(i)}"] = history
            print(f"\r{name}: {t}/{len(sample)}", end="", flush=True)
        print()

        out = pd.DataFrame(rows)
        out.to_csv(os.path.join(results_dir, f"recourse_{name}.csv"), index=False)

        s = summarize(out, a.check)
        summary["models"][name] = s
        print(f"  status: {s['status']}")
        print(
            f"  median cost {s.get('cost_median', float('nan')):.3f}, "
            f"median nodes {s['nodes_median']:.0f}, median seconds {s['seconds_median']:.2f}"
        )
        if a.check:
            print(f"  matches scipy milp: {s['matches_milp']}/{s['applicants']}")

    with open(os.path.join(results_dir, "recourse_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(results_dir, "recourse_history.json"), "w") as f:
        json.dump(histories, f)


if __name__ == "__main__":
    main()
