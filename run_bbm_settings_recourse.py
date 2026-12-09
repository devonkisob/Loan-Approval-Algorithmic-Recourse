"""Investigates which Branch and Bound settings have an effect.

Solves the same applicants under every combination of
    branching       "sos" (split a candidate group in two) | "var" (one binary to 0 or 1)
    node selection  "best" (lowest LP bound first)          | "depth" (deepest node first)
    warm start      on (cheapest single-variable change)    | off (no starting incumbent)
Every setting is exact, so the optimal cost should be identical across all 8 runs of an
applicant. Only the work changes: nodes, LP solves, time and why nodes were pruned.

    python run_bbm_settings_recourse.py --n 50 --models logistic
    python run_bbm_settings_recourse.py --n 50 --models logistic --check      # also compare with milp

Uses the same applicants as run_recourse.py with the same --n.

Writes output/results/bbm_settings_<date>_<time>_<models>/:
    bbm_settings_<model>.csv     one row per (applicant, setting)
    bbm_settings_summary.json    totals per setting and the warm-start comparison
    bbm_settings_history.json    convergence history (seconds, incumbent, lower bound) per run
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd

from optimization.bbm import branch_and_bound, solve_reference
from optimization.formulation import Conversion, CostPenalty
from recourse.data import load_data

SEED = 0
REFERENCE = ("sos", "best", True)  # the setting run_recourse.py uses
SETTINGS = list(itertools.product(["sos", "var"], ["best", "depth"], [True, False]))


def label(branching, selection, warm):
    return f"{branching}/{selection}/{'warm' if warm else 'cold'}"


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Loan_approval_data_2025.csv")
    p.add_argument("--out", default="output")
    p.add_argument(
        "--n", type=int, default=50, help="applicants (same sample as run_recourse.py)"
    )
    p.add_argument("--models", nargs="+", default=["logistic"])
    p.add_argument("--time-limit", type=float, default=60.0, help="seconds per run")
    p.add_argument(
        "--check", action="store_true", help="also solve with scipy.optimize.milp"
    )
    return p.parse_args()


def same_cost(a, b):
    if math.isinf(a) or math.isinf(b):
        return math.isinf(a) and math.isinf(b)
    return abs(a - b) <= 1e-6 * max(1.0, abs(a))


def solve_settings(problem: Conversion, time_limit: float):
    """Run all 8 settings on one applicant -> list of rows, dict of histories."""
    p = problem.milp()
    ws = problem.warm_start()
    inc = None if ws is None else (problem.encode(ws[0]), ws[1])
    rows, hist = [], {}
    for branching, selection, warm in SETTINGS:
        r = branch_and_bound(
            p,
            incumbent=inc if warm else None,
            node_selection=selection,
            branching=branching,
            time_limit=time_limit,
        )
        row = {
            "setting": label(branching, selection, warm),
            "branching": branching,
            "node_selection": selection,
            "warm_start": warm,
            "status": r.status,
            "cost": r.obj,
            "gap": r.gap,
            "nodes": r.nodes,
            "lp_solves": 1 + 2 * r.nodes,  # root + two children per branched node
            "pruned_infeasible": r.pruned["infeasible"],
            "pruned_bound": r.pruned["bound"],
            "pruned_integral": r.pruned["integral"],
            "seconds": r.seconds,
            "root_lp_bound": r.root_bound,
            "warm_start_cost": np.nan if ws is None else ws[1],
            "n_binaries": int(problem.nv),
        }
        if r.x is not None:
            row["approved_by_model"] = problem.check(problem.decode(r.x))
        rows.append(row)
        hist[row["setting"]] = r.history
    return rows, hist


def summarize(out: pd.DataFrame) -> dict:
    s = {}
    for name, g in out.groupby("setting", sort=False):
        s[name] = {
            "runs": len(g),
            "status": g.status.value_counts().to_dict(),
            "same_cost_as_reference": int(g.matches_reference.sum()),
            "nodes_median": float(g.nodes.median()),
            "nodes_mean": float(g.nodes.mean()),
            "nodes_max": int(g.nodes.max()),
            "seconds_median": float(g.seconds.median()),
            "seconds_mean": float(g.seconds.mean()),
            "seconds_total": float(g.seconds.sum()),
            "pruned_bound_total": int(g.pruned_bound.sum()),
            "pruned_infeasible_total": int(g.pruned_infeasible.sum()),
            "pruned_integral_total": int(g.pruned_integral.sum()),
            # left-open gap of runs that hit the time limit (0 if all finished)
            "gap_max": (
                float(g.gap[np.isfinite(g.gap)].max())
                if np.isfinite(g.gap).any()
                else None
            ),
        }
        if "matches_milp" in g:
            s[name]["matches_milp"] = int(g.matches_milp.sum())

    # warm start: paired comparison, same applicant, same branching and node selection
    warm = {}
    for (b, sel), g in out.groupby(["branching", "node_selection"], sort=False):
        on = g[g.warm_start].set_index("applicant")
        off = g[~g.warm_start].set_index("applicant")
        both = on.join(off, lsuffix="_on", rsuffix="_off", how="inner")
        both = both[(both.status_on == "optimal") & (both.status_off == "optimal")]
        has_ws = both.warm_start_cost_on.notna()
        warm[f"{b}/{sel}"] = {
            "applicants_compared": len(both),
            "nodes_saved_median": float((both.nodes_off - both.nodes_on).median()),
            "nodes_ratio_on_over_off_median": float(
                (both.nodes_on / both.nodes_off.clip(lower=1)).median()
            ),
            "seconds_ratio_on_over_off_median": float(
                (both.seconds_on / both.seconds_off).median()
            ),
            "applicants_warm_start_found": int(has_ws.sum()),
            "warm_start_already_optimal": int(
                np.isclose(both.warm_start_cost_on[has_ws], both.cost_on[has_ws]).sum()
            ),
        }
    return {"by_setting": s, "warm_start_effect": warm}


def main():
    a = parse()
    run_id = datetime.now().strftime("%Y%m%d_%H%M")
    results_dir = os.path.join(
        a.out, "results", f"bbm_settings_{run_id}_{'_'.join(a.models)}"
    )
    os.makedirs(results_dir, exist_ok=True)
    print(f"writing to {results_dir}")

    with open(os.path.join(a.out, "models", "models.pkl"), "rb") as f:
        saved = pickle.load(f)
    fmap = saved["feature_map"]
    df = load_data(a.data)
    train, test = df.iloc[saved["train_idx"]], df.iloc[saved["test_idx"]]
    cost = CostPenalty(train)

    # same applicants as run_recourse.py: test rows denied by both models
    Z = fmap.transform(test)
    denied = test[(saved["logistic"].logit(Z) < 0) & (saved["relu_net"].logit(Z) < 0)]
    sample = np.random.default_rng(SEED).choice(
        denied.index.to_numpy(), size=min(a.n, len(denied)), replace=False
    )
    print(f"{len(sample)} applicants x {len(SETTINGS)} settings")

    summary = {
        "settings": {
            "models": a.models,
            "n_applicants": len(sample),
            "seed": SEED,
            "time_limit": a.time_limit,
            "check": a.check,
            "reference_setting": label(*REFERENCE),
        },
        "models": {},
    }
    histories = {}
    for name in a.models:
        rows = []
        for t, i in enumerate(sample, 1):
            problem = Conversion(saved[name], fmap, cost, df.loc[[i]])
            r, h = solve_settings(problem, a.time_limit)
            ref = next(x for x in r if x["setting"] == label(*REFERENCE))
            ref_ok = ref["status"] in ("optimal", "infeasible")
            for x in r:
                x["applicant"] = int(i)
                x["matches_reference"] = (
                    ref_ok
                    and x["status"] != "limit"
                    and same_cost(x["cost"], ref["cost"])
                )
            if a.check:
                status, mcost = solve_reference(problem.milp(), a.time_limit)
                for x in r:
                    x["milp_status"], x["milp_cost"] = status, mcost
                    x["matches_milp"] = (
                        status in ("optimal", "infeasible")
                        and x["status"] != "limit"
                        and same_cost(x["cost"], mcost)
                    )
            rows += r
            for k, v in h.items():
                histories[f"{name}/{int(i)}/{k}"] = v
            print(f"\r{name}: {t}/{len(sample)}", end="", flush=True)
        print()

        out = pd.DataFrame(rows)
        cols = ["applicant"] + [c for c in out.columns if c != "applicant"]
        out[cols].to_csv(
            os.path.join(results_dir, f"bbm_settings_{name}.csv"), index=False
        )
        s = summarize(out)
        summary["models"][name] = s

        print(
            f"  {'setting':18s} {'optimal':>7s} {'limit':>5s} {'same':>5s} "
            f"{'nodes med':>9s} {'mean':>7s} {'max':>6s} {'sec med':>8s} {'sec tot':>8s}"
        )
        for k, v in s["by_setting"].items():
            print(
                f"  {k:18s} {v['status'].get('optimal', 0):7d} {v['status'].get('limit', 0):5d} "
                f"{v['same_cost_as_reference']:5d} {v['nodes_median']:9.1f} {v['nodes_mean']:7.1f} "
                f"{v['nodes_max']:6d} {v['seconds_median']:8.3f} {v['seconds_total']:8.1f}"
            )
        for k, v in s["warm_start_effect"].items():
            print(
                f"  warm start, {k}: median nodes saved {v['nodes_saved_median']:.1f}, "
                f"median node ratio on/off {v['nodes_ratio_on_over_off_median']:.2f}"
            )

    with open(os.path.join(results_dir, "bbm_settings_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    with open(os.path.join(results_dir, "bbm_settings_history.json"), "w") as f:
        json.dump(histories, f)


if __name__ == "__main__":
    main()
