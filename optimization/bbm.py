"""
Branch and bound for 0-1 mixed-integer linear problems.

Branching rules
    "var": x_i = 0 | x_i = 1 on the most fractional binary
    "sos": for a binary in a candidate group (the group sums to 1, ordered by distance from
           the applicant), split the group at the LP solution's mean position k:
           {only candidates <= k} | {only candidates > k}
"""

from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


@dataclass
class MILP:
    """Stores 0-1 mixed integer linear program in the standard form
    for linprog and milp for Scipy."""

    c: np.ndarray  # objective coeffcients
    A_upper_bound: np.ndarray | None  # left side of constraints
    b_upper_bound: np.ndarray | None  # right side of constraints
    A_eq: np.ndarray | None  # one-hot rows
    b_eq: np.ndarray | None
    lower_bound: np.ndarray
    upper_bound: np.ndarray
    integer: np.ndarray  # bool mask over the variables
    groups: list[np.ndarray] = field(
        default_factory=list
    )  # multiple-choice groups (sum == 1)

    @property
    def n_vars(self):
        """Counts number of variables."""
        return len(self.c)

    @property
    def n_constraints(self):
        return sum(
            0 if A is None else A.shape[0] for A in (self.A_upper_bound, self.A_eq)
        )


@dataclass
class BBResult:
    status: str  # "optimal", "infeasible" or "limit"
    x: np.ndarray | None  # best solution vector
    obj: float  # cost of the solution
    bound: float  # best lower bound on the optimal cost
    nodes: int  # nodes branched on
    pruned: dict  # nodes pruned by reason
    seconds: float
    root_bound: float  # LP relaxation value at the root
    history: list  # (seconds, incumbent, lower bound)

    @property
    def gap(self) -> float:
        """Distance between best solution and lower bound."""
        if not math.isfinite(self.obj):
            return math.inf
        return max(0.0, self.obj - self.bound) / max(abs(self.obj), 1e-12)


def solve_lp(p: MILP, lb: np.ndarray, ub: np.ndarray):
    """Solves 1 LP relaxation with the given variable bounds -> (value, x), or (inf, None) if infeasible."""
    r = linprog(
        p.c,
        A_ub=p.A_upper_bound,
        b_ub=p.b_upper_bound,
        A_eq=p.A_eq,
        b_eq=p.b_eq,
        bounds=np.column_stack([lb, ub]),
        method="highs",
    )
    if r.status == 0:
        return float(r.fun), r.x
    if r.status == 2:
        return math.inf, None
    raise RuntimeError(f"LP relaxation failed: {r.message}")


def branch_and_bound(
    p: MILP,
    incumbent: tuple[np.ndarray, float] | None = None,
    node_selection: str = "best",
    branching: str = "sos",
    int_tol: float = 1e-6,
    gap_tol: float = 1e-6,
    time_limit: float | None = None,
) -> BBResult:
    """Solve p to global optimality (or until a limit) with LP-based branch and bound.

    incumbent       optional feasible (x, cost) to start from: a warm start only changes speed,
                    never the optimum
    node_selection  "best"  : open node with the lowest LP bound first (fewest nodes)
                    "depth" : deepest node first (finds incumbents fast, little memory)
    branching       "sos" or "var", see the module docstring
    """
    t0 = time.perf_counter()
    best_x, best_obj = (
        (None, math.inf) if incumbent is None else (incumbent[0], float(incumbent[1]))
    )
    group_of = np.full(p.n_vars, -1)
    for g, idx in enumerate(p.groups):
        group_of[idx] = g

    heap, tie = [], itertools.count()
    stats = {"nodes": 0}
    pruned = {"infeasible": 0, "bound": 0, "integral": 0}
    history = []

    def cutoff():
        """Returns the value for beatable nodes."""
        return best_obj - gap_tol * max(1.0, abs(best_obj))

    def lower_bound():
        if not heap:
            return best_obj
        open_min = heap[0][2] if node_selection == "best" else min(n[2] for n in heap)
        return min(open_min, best_obj)

    def log():
        """Logs the convergence snapshot."""
        history.append((time.perf_counter() - t0, best_obj, lower_bound()))

    def evaluate(lb, ub, depth):
        """Solve the node's relaxation, then prune it, accept it as incumbent, or queue it."""
        nonlocal best_x, best_obj
        obj, x = solve_lp(p, lb, ub)
        if x is None:  # prune bc infeasible
            pruned["infeasible"] += 1
            return obj
        if obj >= cutoff():  # prune bc nothing below can be cheaper
            pruned["bound"] += 1
            return obj
        frac = np.where(p.integer, np.abs(x - np.round(x)), 0.0)
        i = int(np.argmax(frac))
        if frac[i] <= int_tol:  # current best solution
            pruned["integral"] += 1
            best_x, best_obj = np.where(p.integer, np.round(x), x), obj
            log()
            return obj
        key = (obj, -depth) if node_selection == "best" else (-depth, obj)
        heapq.heappush(heap, (key, next(tie), obj, depth, lb, ub, x, i))
        return obj

    def children(lb, ub, x, i):
        g = group_of[i]
        if branching == "sos" and g >= 0:
            idx = p.groups[g]
            w = np.clip(x[idx], 0.0, None)
            split = math.floor(np.dot(np.arange(len(idx)), w) / w.sum())
            left_ub, right_ub = ub.copy(), ub.copy()
            left_ub[idx[split + 1 :]] = 0.0  # keep candidates 0..split
            right_ub[idx[: split + 1]] = 0.0  # keep candidates split+1..end
            return [(lb, left_ub), (lb.copy(), right_ub)]
        down_ub, up_lb = ub.copy(), lb.copy()
        down_ub[i] = math.floor(x[i])
        up_lb[i] = math.ceil(x[i])
        return [(lb, down_ub), (up_lb, ub)]

    root_bound = evaluate(
        p.lower_bound.astype(float).copy(), p.upper_bound.astype(float).copy(), 0
    )
    log()
    status = None
    while heap:
        if time_limit and time.perf_counter() - t0 > time_limit:
            status = "limit"
            break
        _, _, obj, depth, lb, ub, x, i = heapq.heappop(heap)
        if obj >= cutoff():  # the incumbent improved after this node was queued
            pruned["bound"] += 1
            continue
        stats["nodes"] += 1
        for clb, cub in children(lb, ub, x, i):
            evaluate(clb, cub, depth + 1)
        if stats["nodes"] % 50 == 0:
            log()

    if status is None:
        status = "optimal" if best_x is not None else "infeasible"
    bound = lower_bound()
    log()
    return BBResult(
        status,
        best_x,
        best_obj,
        bound,
        stats["nodes"],
        pruned,
        time.perf_counter() - t0,
        root_bound,
        history,
    )


def solve_reference(p: MILP, time_limit: float | None = None):
    """Solve the same MILP with scipy.optimize.milp (HiGHS's own branch and cut), to check
    branch_and_bound. Returns (status, cost) with status "optimal", "infeasible" or "other".
    """
    cons = []
    if p.A_upper_bound is not None:
        cons.append(LinearConstraint(p.A_upper_bound, -np.inf, p.b_upper_bound))
    if p.A_eq is not None:
        cons.append(LinearConstraint(p.A_eq, p.b_eq, p.b_eq))
    opts = {} if time_limit is None else {"time_limit": time_limit}
    r = milp(
        p.c,
        constraints=cons,
        integrality=p.integer.astype(int),
        bounds=Bounds(p.lower_bound, p.upper_bound),
        options=opts,
    )
    status = {0: "optimal", 2: "infeasible"}.get(r.status, "other")
    return status, (float(r.fun) if r.status == 0 else math.inf)
