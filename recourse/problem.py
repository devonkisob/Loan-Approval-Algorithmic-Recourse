"""The recourse problem as a mixed-integer linear program in standard form.

min c.v  s.t.  A_ub v <= b_ub,  A_eq v = b_eq,  lb <= v <= ub,  v_i integer where integrality_i = 1

Variable vector v = [grid binaries | h_1, d_1 | h_2, d_2 | ...]

  grid binaries  one block per design variable, exactly one picked (A_eq). Index 0 of a block is
                 the current value (cost 0), later indices move further in the allowed direction.
  
  h_l, d_l       ReLU net only: post-activations (continuous) and on/off binaries of hidden layer l,
                 linked by the big-M constraints
                     h >= a,  h <= a - L(1 - d),  h <= U d,  0 <= h <= max(U, 0),
                 where a is the pre-activation and [L, U] its bounds from interval arithmetic.
                 Units with U <= 0 or L >= 0 are stable: their d is fixed through lb/ub.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from .data import DESIGN_VARS
from .models import LogisticModel, ReLUNet

DIRECTION = {"annual_income": 1, "savings_assets": 1, "credit_score": 1,
             "current_debt": -1, "loan_amount": -1}


class ActionSpace:
    """Candidate grids and the log-percentile cost, both built from the training data."""

    def __init__(self, df_train: pd.DataFrame, n_grid: int = 101, frozen=()):
        self.n = len(df_train)
        self.sorted = {v: np.sort(df_train[v].to_numpy()) for v in DESIGN_VARS}
        levels = np.linspace(0, 1, n_grid)
        self.grid = {v: np.unique(np.quantile(self.sorted[v], levels).round().astype(np.int64))
                     for v in DESIGN_VARS}
        self.frozen = set(frozen)

    def Q(self, var, x):
        q = np.searchsorted(self.sorted[var], x, side="right") / (self.n + 1)
        return np.clip(q, 1 / (self.n + 1), self.n / (self.n + 1))

    def candidates(self, var, x0: int) -> np.ndarray:
        if var in self.frozen:
            return np.array([x0], dtype=np.int64)
        d = DIRECTION[var]
        g = self.grid[var][(self.grid[var] - x0) * d > 0]
        return np.concatenate([[x0], g if d > 0 else g[::-1]]).astype(np.int64)

    def cost(self, var, x0: int, values) -> np.ndarray:
        values = np.asarray(values)
        q0, q = self.Q(var, x0), self.Q(var, values)
        return np.where(values >= x0, np.log((1 - q0) / (1 - q)), np.log(q0 / q))


@dataclass
class Instance:
    model_type: str
    x: np.ndarray
    values: list
    costs: list
    blocks: list
    c: np.ndarray
    A_ub: np.ndarray
    b_ub: np.ndarray
    A_eq: np.ndarray
    b_eq: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    integrality: np.ndarray
    relu_binaries: np.ndarray
    eps: float
    max_changes: int | None
    model: object = field(repr=False)
    fmap: object = field(repr=False)
    z0: np.ndarray = field(repr=False)

    @property
    def n(self) -> int:
        return len(self.c)

    @property
    def n_grid_binaries(self) -> int:
        return self.blocks[-1].stop

    def lp_arrays(self):
        return self.c, self.A_ub, self.b_ub, self.A_eq, self.b_eq

    def bounds(self) -> np.ndarray:
        return np.column_stack([self.lb, self.ub])

    def decode(self, v):
        xp = np.array([vals[int(np.argmax(v[blk]))] for vals, blk in zip(self.values, self.blocks)])
        cost = sum(float(cs[int(np.argmax(v[blk]))]) for cs, blk in zip(self.costs, self.blocks))
        return xp, cost

    def g(self, xp) -> float:
        z = self.z0.copy()
        for j, var in enumerate(DESIGN_VARS):
            z[self.fmap.design_cols[var]] = self.fmap.design_features(var, [xp[j]])[0]
        return float(self.model.logit(z[None])[0])

    def is_valid(self, xp, tol: float = 1e-7) -> bool:
        ok = self.g(xp) >= self.eps - tol
        if self.max_changes is not None:
            ok &= int(np.sum(np.asarray(xp) != self.x)) <= self.max_changes
        return bool(ok)

    def size(self) -> dict:
        return {"variables": self.n, "grid_binaries": self.n_grid_binaries,
                "relu_binaries_unstable": len(self.relu_binaries),
                "continuous": int(np.sum(self.integrality == 0)),
                "ineq_constraints": len(self.b_ub), "eq_constraints": len(self.b_eq)}


def build_instance(model, fmap, applicant, space: ActionSpace, eps: float = 1e-4,
                   max_changes: int | None = None, big_m: float | None = None) -> Instance:
    """applicant: one row of the raw dataframe (Series or 1-row DataFrame).
    big_m: None uses interval-arithmetic bounds per unit; a number uses [-big_m, big_m] for every unit."""
    if isinstance(applicant, pd.Series):
        applicant = applicant.to_frame().T.infer_objects()
    z0 = fmap.transform(applicant)[0]
    x = applicant[DESIGN_VARS].to_numpy(np.int64)[0]

    values = [space.candidates(var, x[j]) for j, var in enumerate(DESIGN_VARS)]
    costs = [space.cost(var, x[j], values[j]) for j, var in enumerate(DESIGN_VARS)]
    starts = np.cumsum([0] + [len(v) for v in values])
    blocks = [slice(int(starts[j]), int(starts[j + 1])) for j in range(len(DESIGN_VARS))]
    nb = int(starts[-1])

    hidden = model.hidden_sizes if isinstance(model, ReLUNet) else []
    n = nb + 2 * sum(hidden)

    # model input as an affine function of v: z = P v + p0, with box bounds [zl, zu]
    P, p0 = np.zeros((len(z0), n)), z0.copy()
    zl, zu = z0.copy(), z0.copy()
    for j, var in enumerate(DESIGN_VARS):
        idx = fmap.design_cols[var]
        F = fmap.design_features(var, values[j])
        P[np.ix_(idx, range(blocks[j].start, blocks[j].stop))] = F.T
        p0[idx], zl[idx], zu[idx] = 0.0, F.min(0), F.max(0)

    c = np.zeros(n)
    c[:nb] = np.concatenate(costs)
    lb, ub = np.zeros(n), np.ones(n)
    integrality = np.zeros(n)
    integrality[:nb] = 1
    A_ub, b_ub = [], []
    A_eq = np.zeros((len(blocks), n))
    for j, blk in enumerate(blocks):
        A_eq[j, blk] = 1.0
    b_eq = np.ones(len(blocks))
    if max_changes is not None:
        r = np.zeros(n)
        r[[blk.start for blk in blocks]] = -1.0
        A_ub.append(r)
        b_ub.append(max_changes - len(blocks))

    if isinstance(model, LogisticModel):
        out_w, out_b = model.w, model.b
        unstable = []
    elif isinstance(model, ReLUNet):
        unstable, col = [], nb
        for W, b in zip(model.weights[:-1], model.biases[:-1]):
            H = W.shape[1]
            h_idx, d_idx = np.arange(col, col + H), np.arange(col + H, col + 2 * H)
            col += 2 * H
            A, a0 = W.T @ P, W.T @ p0 + b
            if big_m is None:
                L = np.maximum(W, 0).T @ zl + np.minimum(W, 0).T @ zu + b
                U = np.maximum(W, 0).T @ zu + np.minimum(W, 0).T @ zl + b
            else:
                L, U = np.full(H, -big_m), np.full(H, big_m)
            for k in range(H):
                hk, dk = h_idx[k], d_idx[k]
                r = A[k].copy(); r[hk] -= 1.0
                A_ub.append(r); b_ub.append(-a0[k])
                r = -A[k].copy(); r[hk] += 1.0; r[dk] -= L[k]
                A_ub.append(r); b_ub.append(a0[k] - L[k])
                r = np.zeros(n); r[hk] = 1.0; r[dk] = -max(U[k], 0.0)
                A_ub.append(r); b_ub.append(0.0)
                ub[hk] = max(U[k], 0.0)
                integrality[dk] = 1
                if U[k] <= 0:
                    ub[dk] = 0.0
                elif L[k] >= 0:
                    lb[dk] = 1.0
                else:
                    unstable.append(dk)
            P, p0 = np.zeros((H, n)), np.zeros(H)
            P[np.arange(H), h_idx] = 1.0
            zl, zu = np.maximum(L, 0), np.maximum(U, 0)
        out_w, out_b = model.weights[-1][:, 0], float(model.biases[-1][0])
    else:
        raise TypeError(f"unsupported model {type(model).__name__}")

    A_ub.append(-(out_w @ P))
    b_ub.append(out_w @ p0 + out_b - eps)

    return Instance("logistic" if isinstance(model, LogisticModel) else "relu_net", x, values,
                    costs, blocks, c, np.array(A_ub), np.array(b_ub, float), A_eq, b_eq, lb, ub,
                    integrality, np.array(unstable, dtype=int), eps, max_changes, model, fmap, z0)


@dataclass
class Solution:
    status: str          # "optimal" | "infeasible" | "time_limit"
    cost: float
    xp: np.ndarray | None
    v: np.ndarray | None
    seconds: float


def solve_reference(inst: Instance, time_limit: float | None = None, relax: bool = False) -> Solution:
    """Ground truth from scipy.optimize.milp (HiGHS). relax=True solves the LP relaxation."""
    t0 = time.perf_counter()
    res = milp(inst.c, integrality=np.zeros(inst.n) if relax else inst.integrality,
               bounds=Bounds(inst.lb, inst.ub),
               constraints=[LinearConstraint(inst.A_ub, -np.inf, inst.b_ub),
                            LinearConstraint(inst.A_eq, inst.b_eq, inst.b_eq)],
               options={} if time_limit is None else {"time_limit": time_limit})
    secs = time.perf_counter() - t0
    if res.status == 0:
        if relax:
            return Solution("optimal", float(res.fun), None, res.x, secs)
        xp, cost = inst.decode(np.round(res.x[:inst.n_grid_binaries]))
        return Solution("optimal", cost, xp, res.x, secs)
    if res.status == 1:
        return Solution("time_limit", np.nan, None, None, secs)
    return Solution("infeasible", np.inf, None, None, secs)


def denied_applicants(df, idx, fmap, models, n: int | None = None, seed: int = 0) -> np.ndarray:
    """Row indices in idx that every model denies, optionally a random subset of size n."""
    idx = np.asarray(idx)
    Z = fmap.transform(df.iloc[idx])
    pool = idx[np.all([m.logit(Z) < 0 for m in models], axis=0)]
    if n is not None and n < len(pool):
        pool = np.sort(np.random.default_rng(seed).choice(pool, n, replace=False))
    return pool
