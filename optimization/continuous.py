"""Continuous comparison method: smoothed cost + multistart SLSQP

Each design variable moves continuously from its current value toward its training bound,
    x'_j = x0_j + t_j (bound_j - x0_j),   t_j in [0, 1]   (t = 0: no change),
which puts every variable on the same scale. The empirical CDF is replaced by a monotone PCHIP
interpolant so the cost is differentiable, and SLSQP solves

    min_t  sum_j c~_j(t_j)   s.t.  logit(x'(t)) >= eps,   0 <= t <= 1

from several starting points. Each result is rounded onto the branch-and-bound candidate
grid (cheapest approved combination of the bracketing candidates) and re-scored with the exact cost and the true model, so it compares directly
with the proven optimum of the same MILP (a rounded, approved point can never cost less than that optimum).
"""

from __future__ import annotations

import itertools
import time

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

from optimization.formulation import DIRECTION, CostPenalty, Conversion
from recourse.data import DESIGN_VARS

SIGN = np.array([DIRECTION[v] for v in DESIGN_VARS], float)


class SmoothCDF:
    """Monotone PCHIP through the empirical CDF used by CostPenalty, on thinned knots."""

    def __init__(self, cost: CostPenalty, n_knots: int = 201):
        self.lo, self.hi = 0.5 / (cost.n + 1), (cost.n + 0.5) / (cost.n + 1)
        self.cdf = {}
        for v in DESIGN_VARS:
            u = np.unique(cost.sorted[v])
            idx = np.unique(np.linspace(0, len(u) - 1, n_knots).round().astype(int))
            self.cdf[v] = PchipInterpolator(u[idx].astype(float),
                                            cost.translate_percentile(v, u[idx]))

    def Q(self, v, x):
        return np.clip(self.cdf[v](x), self.lo, self.hi)


class ContinuousRecourse:
    def __init__(self, problem: Conversion, smooth: SmoothCDF):
        self.p, self.s = problem, smooth
        self.x0 = np.array([problem.x0[v] for v in DESIGN_VARS], float)
        bound = np.array([problem.cost.upper_bound[v] if DIRECTION[v] > 0
                          else problem.cost.lower_bound[v] for v in DESIGN_VARS], float)
        self.span = bound - self.x0
        self.span[np.sign(self.span) != SIGN] = 0.0          # already at or past the bound
        self.free = np.flatnonzero(self.span != 0)
        self.q0 = np.array([smooth.Q(v, x) for v, x in zip(DESIGN_VARS, self.x0)])
        self.cols = [problem.fmap.design_cols[v] for v in DESIGN_VARS]

    def x_of(self, t_free):
        t = np.zeros(len(DESIGN_VARS))
        t[self.free] = t_free
        return self.x0 + t * self.span

    def cost(self, t_free) -> float:
        x = self.x_of(t_free)
        q = np.array([self.s.Q(v, xj) for v, xj in zip(DESIGN_VARS, x)])
        up = np.log((1 - self.q0) / (1 - q))
        down = np.log(self.q0 / q)
        return float(np.sum(np.where(SIGN > 0, up, down)))

    def logit(self, t_free) -> float:
        x = self.x_of(t_free)
        z = self.p.z0.copy()
        for j, v in enumerate(DESIGN_VARS):
            z[self.cols[j]] = self.p.fmap.design_features(v, [x[j]])[0]
        return float(self.p.model.logit(z[None])[0])

    def round_to_grid(self, x) -> tuple[list[int], bool]:
        """Cheapest approved grid point among the candidates bracketing x' in each variable
        (at most 2^5 combinations). Falls back to rounding every variable outward."""
        options = []
        for j, v in enumerate(DESIGN_VARS):
            cands = self.p.cands[v]
            reach = (cands - self.x0[j]) * SIGN[j] >= (x[j] - self.x0[j]) * SIGN[j] - 1e-6
            k = int(np.argmax(reach)) if reach.any() else len(cands) - 1
            options.append([k - 1, k] if k > 0 and cands[k] != round(x[j]) else [k])
        best, best_cost = None, np.inf
        for choice in itertools.product(*options):
            c = self.p._choice_cost(choice)
            if c < best_cost and self.p.true_logit(choice) >= self.p.eps:
                best, best_cost = list(choice), c
        if best is None:
            return [o[-1] for o in options], False
        return best, True

    def solve(self, t_start, maxiter: int = 200) -> dict:
        t0 = time.perf_counter()
        if len(self.free) == 0:
            res_x, ok, msg, nit, nfev = np.zeros(0), False, "no free variables", 0, 0
        else:
            res = minimize(self.cost, t_start[self.free], method="SLSQP",
                           bounds=[(0.0, 1.0)] * len(self.free),
                           constraints=[{"type": "ineq",
                                         "fun": lambda t: self.logit(t) - self.p.eps}],
                           options={"maxiter": maxiter, "ftol": 1e-10})
            res_x, ok, msg, nit, nfev = res.x, bool(res.success), res.message, res.nit, res.nfev
        secs = time.perf_counter() - t0

        x_end = self.x_of(res_x) if len(self.free) else self.x0.copy()
        choice, approved = self.round_to_grid(x_end)
        cont_logit = self.logit(res_x) if len(self.free) else self.logit(np.zeros(0))
        return {
            "success": ok, "message": msg, "nit": int(nit), "nfev": int(nfev), "seconds": secs,
            "cont_cost": self.cost(res_x) if len(self.free) else 0.0,
            "cont_logit": cont_logit,
            "cont_feasible": cont_logit >= self.p.eps - 1e-6,
            "x_start": self.x_of(t_start[self.free]) if len(self.free) else self.x0.copy(),
            "x_end": x_end,
            "choice": choice,
            "rounded_values": self.p.values(choice),
            "rounded_cost": self.p._choice_cost(choice),
            "rounded_approved": approved,
        }

    def starts(self, n: int, rng) -> np.ndarray:
        """Start 0 is the applicant's current values; the rest are uniform in the box."""
        S = rng.uniform(0, 1, (n, len(DESIGN_VARS)))
        S[0] = 0.0
        return S
