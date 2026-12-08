"""multistart SLSQP on the smoothed continuous problem vs. the proven optimum.

    python run_slsqp.py --n 200 --workers 8

Uses the same applicant sample as run_recourse.py with the same --n. The proven optimum of each
applicant's MILP is computed with scipy.optimize.milp.

Writes output/results/slsqp_<date>_<time>/:
    slsqp_starts_<model>.csv      one row per (applicant, start)
    slsqp_applicants_<model>.csv  one row per applicant
    slsqp_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

from optimization.bbm import solve_reference
from optimization.continuous import ContinuousRecourse, SmoothCDF
from optimization.formulation import Conversion, CostPenalty
from recourse.data import DESIGN_VARS, load_data

SEED = 0
OPT_TOL = 1e-6
_W = {}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Loan_approval_data_2025.csv")
    p.add_argument("--out", default="output")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--models", nargs="+", default=["logistic", "relu_net"])
    p.add_argument("--starts", type=int, default=30)
    p.add_argument("--time-limit", type=float, default=120.0, help="milp seconds per applicant")
    p.add_argument("--workers", type=int, default=1)
    return p.parse_args()


def _init(data, out):
    with open(os.path.join(out, "models", "models.pkl"), "rb") as f:
        saved = pickle.load(f)
    df = load_data(data)
    cost = CostPenalty(df.iloc[saved["train_idx"]])
    _W.update(saved=saved, df=df, cost=cost, smooth=SmoothCDF(cost))


def _solve_applicant(task):
    name, i, n_starts, time_limit = task
    try:
        problem = Conversion(_W["saved"][name], _W["saved"]["feature_map"], _W["cost"],
                             _W["df"].loc[[i]])
        status, opt = solve_reference(problem.milp(), time_limit)
        if status not in ("optimal", "infeasible"):
            opt = math.nan
        cont = ContinuousRecourse(problem, _W["smooth"])
        rng = np.random.default_rng([SEED, int(i)])
        rows = []
        for s, t_start in enumerate(cont.starts(n_starts, rng)):
            r = cont.solve(t_start)
            row = {"applicant": int(i), "start": s, "from_current": s == 0,
                   **{k: r[k] for k in ("success", "message", "nit", "nfev", "seconds",
                                        "cont_cost", "cont_logit", "cont_feasible", "rounded_cost",
                                        "rounded_approved")}}
            for j, v in enumerate(DESIGN_VARS):
                row[f"{v}_before"] = problem.x0[v]
                row[f"{v}_start"] = r["x_start"][j]
                row[f"{v}_end"] = r["x_end"][j]
                row[f"{v}_rounded"] = r["rounded_values"][v]
            row["opt_cost"] = opt
            row["ratio"] = (r["rounded_cost"] / opt
                            if r["rounded_approved"] and math.isfinite(opt) and opt > 0 else np.nan)
            rows.append(row)
        return name, rows, {"opt_status": status}, None
    except Exception as e:  # keep the run alive; the applicant is reported as an error
        return name, [], {"applicant": int(i)}, repr(e)


def per_applicant(starts: pd.DataFrame, meta: dict) -> pd.DataFrame:
    out = []
    for i, g in starts.groupby("applicant"):
        ok = g[g.rounded_approved]
        hit = ok.ratio <= 1 + OPT_TOL
        cur = g[g.from_current].iloc[0]
        out.append({
            "applicant": i, **meta[i], "opt_cost": g.opt_cost.iloc[0], "n_starts": len(g),
            "n_success": int(g.success.sum()),
            "n_rounded_approved": len(ok),
            "best_rounded_cost": ok.rounded_cost.min() if len(ok) else np.inf,
            "best_ratio": ok.ratio.min() if len(ok) else np.nan,
            "median_ratio": ok.ratio.median() if len(ok) else np.nan,
            "share_starts_optimal": float(hit.sum() / len(g)),
            "current_start_ratio": cur.ratio,
            "current_start_optimal": bool(cur.rounded_approved and cur.ratio <= 1 + OPT_TOL),
            "n_distinct_solutions": ok[[f"{v}_rounded" for v in DESIGN_VARS]]
            .drop_duplicates().shape[0],
            "seconds": g.seconds.sum(),
        })
    return pd.DataFrame(out)


def summarize(starts: pd.DataFrame, apps: pd.DataFrame, errors: list) -> dict:
    has = apps[np.isfinite(apps.opt_cost)]
    none = apps[np.isinf(apps.opt_cost)]
    s = {
        "applicants": len(apps), "errors": len(errors),
        "with_recourse": len(has), "no_recourse": len(none),
        "optimum_unknown": int(apps.opt_cost.isna().sum()),
        "starts_total": len(starts),
        "share_starts_slsqp_success": float(starts.success.mean()),
        "share_starts_cont_feasible": float(starts.cont_feasible.mean()),
        "share_starts_rounded_approved": float(starts.rounded_approved.mean()),
        "seconds_per_applicant_median": float(apps.seconds.median()),
        "nit_median": float(starts.nit.median()),
        # rounded approved points are feasible grid points, so they can never beat the proven optimum
        "min_ratio_sanity": float(starts.ratio.min()) if starts.ratio.notna().any() else None,
        # applicants milp proved have no recourse, but some rounded SLSQP point was approved
        "false_recourse": int((none.n_rounded_approved > 0).sum()),
    }
    if len(has):
        s.update({
            "share_best_of_starts_optimal": float((has.best_ratio <= 1 + OPT_TOL).mean()),
            "share_best_of_starts_within_1pct": float((has.best_ratio <= 1.01).mean()),
            "share_current_start_within_1pct": float((has.current_start_ratio <= 1.01).mean()),
            "share_current_start_optimal": float(has.current_start_optimal.mean()),
            "share_starts_optimal_mean": float(has.share_starts_optimal.mean()),
            "best_ratio_median": float(has.best_ratio.median()),
            "median_ratio_median": float(has.median_ratio.median()),
            "current_start_ratio_median": float(has.current_start_ratio.median()),
            "n_distinct_solutions_median": float(has.n_distinct_solutions.median()),
        })
    return s


def main():
    a = parse()
    results_dir = os.path.join(a.out, "results",
                               f"slsqp_{datetime.now().strftime('%Y%m%d_%H%M')}")
    os.makedirs(results_dir, exist_ok=True)
    print(f"writing to {results_dir}")

    _init(a.data, a.out)
    saved, df = _W["saved"], _W["df"]
    test = df.iloc[saved["test_idx"]]
    Z = saved["feature_map"].transform(test)
    denied = test[(saved["logistic"].logit(Z) < 0) & (saved["relu_net"].logit(Z) < 0)]
    sample = np.random.default_rng(SEED).choice(denied.index.to_numpy(),
                                                size=min(a.n, len(denied)), replace=False)
    print(f"{len(sample)} applicants x {a.starts} starts")

    summary = {"settings": {"n_applicants": len(sample), "starts": a.starts, "seed": SEED,
                            "models": a.models}, "models": {}}
    for name in a.models:
        tasks = [(name, int(i), a.starts, a.time_limit) for i in sample]
        if a.workers > 1:
            with ProcessPoolExecutor(a.workers, initializer=_init,
                                     initargs=(a.data, a.out)) as ex:
                results = []
                for t, r in enumerate(ex.map(_solve_applicant, tasks, chunksize=1), 1):
                    results.append(r)
                    print(f"\r{name}: {t}/{len(tasks)}", end="", flush=True)
        else:
            results = []
            for t, task in enumerate(tasks, 1):
                results.append(_solve_applicant(task))
                print(f"\r{name}: {t}/{len(tasks)}", end="", flush=True)
        print()

        rows = [row for _, rs, _, _ in results for row in rs]
        meta = {rs[0]["applicant"]: m for _, rs, m, err in results if err is None and rs}
        errors = [(m, err) for _, _, m, err in results if err is not None]
        for m, err in errors:
            print(f"  error on applicant {m['applicant']}: {err}")

        starts = pd.DataFrame(rows)
        apps = per_applicant(starts, meta)
        starts.to_csv(os.path.join(results_dir, f"slsqp_starts_{name}.csv"), index=False)
        apps.to_csv(os.path.join(results_dir, f"slsqp_applicants_{name}.csv"), index=False)
        s = summarize(starts, apps, errors)
        summary["models"][name] = s
        print(f"  best of {a.starts} starts optimal: {s.get('share_best_of_starts_optimal')}, "
              f"current-values start optimal: {s.get('share_current_start_optimal')}, "
              f"median best ratio {s.get('best_ratio_median')}, "
              f"false recourse {s['false_recourse']}, min ratio {s['min_ratio_sanity']}")

    with open(os.path.join(results_dir, "slsqp_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)


if __name__ == "__main__":
    main()
