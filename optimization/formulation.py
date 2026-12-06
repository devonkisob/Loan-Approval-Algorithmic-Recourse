"""Turns one applicant and the associated model (logistic regression or ReLU) into a mixed-integer linear problem."""

from __future__ import annotations

import numpy as np
import pandas as pd

from optimization.bbm import MILP
from recourse.data import DESIGN_VARS, FeatureMap
from recourse.models import LogisticModel, ReLUNet

# Which way one of the 5 applicable variables can move.
DIRECTION = {
    "annual_income": +1,
    "savings_assets": +1,
    "current_debt": -1,
    "loan_amount": -1,
    "credit_score": +1,
}


class CostPenalty:
    """
    Transforms the data value to a cost percentile to identify realistic changes in range for applicable variables.
    """

    def __init__(self, train: pd.DataFrame):
        self.step: float = 0.01
        self.n = len(train)
        self.sorted = {v: np.sort(train[v].to_numpy(np.int64)) for v in DESIGN_VARS}
        self.lower_bound = {v: int(s[0]) for v, s in self.sorted.items()}
        self.upper_bound = {v: int(s[-1]) for v, s in self.sorted.items()}

    def translate_percentile(self, var, values):
        "Turns a value into its percentile from the dataset. Q̂_j(v) = (#{training applicants with feature j ≤ v} + 0.5) / (n + 1)"
        return (np.searchsorted(self.sorted[var], values, side="right") + 0.5) / (
            self.n + 1
        )

    def cost(self, var, x0, values):
        """
        Calculates the effort it takes to move from one value to another, penalizing greater effort.
        """
        curr_percentile, percentile_end = self.translate_percentile(
            var, x0
        ), self.translate_percentile(var, np.asarray(values))
        if DIRECTION[var] > 0:
            return np.log((1 - curr_percentile) / (1 - percentile_end))
        return np.log(curr_percentile / percentile_end)

    def pick_candidate(self, var, x0: int) -> np.ndarray:
        """
        Builds the list of realistic, applicable change values that the optimizer can pick for one variable.

        Conforms the candidate to be an integer, in the valid direction, and within the bounds.
        """
        tot_values, n, step = self.sorted[var], self.n, self.step
        curr_percentile = float(self.translate_percentile(var, x0))
        if (
            DIRECTION[var] > 0
        ):  # can only increase: candidates above the current value x0
            percentile_end = float(
                self.translate_percentile(var, self.upper_bound[var])
            )
            levels = np.append(
                np.arange(curr_percentile + step, percentile_end, step), percentile_end
            )
            # most training values allowed <= candidate (1e-9 guards against float rounding)
            c = np.floor(levels * (n + 1) - 0.5 + 1e-9).astype(int)
            cand = np.where(
                c < n, tot_values[np.minimum(c, n - 1)] - 1, self.upper_bound[var]
            )
            cand = np.unique(np.minimum(cand, self.upper_bound[var]))
            cand = cand[cand > x0]
        else:  # can only decrease: candidates below the current value x0
            percentile_end = float(
                self.translate_percentile(var, self.lower_bound[var])
            )
            levels = np.append(
                np.arange(curr_percentile - step, percentile_end, -step), percentile_end
            )
            # fewest training values needed <= candidate (1e-9 guards against float rounding)
            c = np.ceil(levels * (n + 1) - 0.5 - 1e-9).astype(int)
            cand = np.where(
                c >= 1, tot_values[np.clip(c - 1, 0, n - 1)], self.lower_bound[var]
            )
            cand = np.unique(np.maximum(cand, self.lower_bound[var]))[::-1]
            cand = cand[cand < x0]

        return np.concatenate([[x0], cand]).astype(np.int64)


class Conversion:
    """Converts applicant -> MILP and MILP answer -> applicant values."""

    def __init__(
        self,
        model,
        fmap: FeatureMap,
        cost: CostPenalty,
        row: pd.DataFrame,
        eps: float = 1e-4,
    ):
        self.model, self.fmap, self.cost, self.eps = model, fmap, cost, eps
        self.x0 = {v: int(row[v].iloc[0]) for v in DESIGN_VARS}
        self.z0 = fmap.transform(row)[0]
        self.cands, self.costs, dz, self.groups = {}, {}, [], []
        start = 0
        for (
            v
        ) in (
            DESIGN_VARS
        ):  # assign each candidate a position in the vector to make it a binary
            cand = cost.pick_candidate(v, self.x0[v])
            feats = fmap.design_features(v, cand)
            d = np.zeros((len(cand), len(fmap.columns)))
            d[:, fmap.design_cols[v]] = feats - feats[0]  # change in standardized input
            self.cands[v], self.costs[v] = cand, cost.cost(v, self.x0[v], cand)
            dz.append(d)
            self.groups.append(np.arange(start, start + len(cand)))
            start += len(cand)
        self.dZ = np.vstack(dz)  # (n_candidates, n_inputs)
        self.c_v = np.concatenate([self.costs[v] for v in DESIGN_VARS])
        self.nv = start

    def milp(self) -> MILP:
        if isinstance(self.model, LogisticModel):
            return self._logistic_milp()
        if isinstance(self.model, ReLUNet):
            return self._relu_milp()
        raise TypeError(type(self.model))

    def _one_hot_rows(self, n_cols):
        A = np.zeros((len(self.groups), n_cols))
        for g, idx in enumerate(self.groups):
            A[g, idx] = 1.0
        return A, np.ones(len(self.groups))

    def _logistic_milp(self) -> MILP:
        """Builds the minimizer function subject to the constraints for logistic regression model."""
        g0 = float(self.model.logit(self.z0[None])[0])
        dg = self.dZ @ self.model.w  # score gain of each candidate
        A_eq, b_eq = self._one_hot_rows(self.nv)
        return MILP(
            c=self.c_v.copy(),
            A_upper_bound=-dg[None, :],
            b_upper_bound=np.array([g0 - self.eps]),  # g0 + dg.v >= eps
            A_eq=A_eq,
            b_eq=b_eq,
            lower_bound=np.zeros(self.nv),
            upper_bound=np.ones(self.nv),
            integer=np.ones(self.nv, bool),
            groups=self.groups,
        )

    def _relu_milp(self) -> MILP:
        """Builds the minimizer function subject to the constraints for ReLU model."""
        weights, biases = self.model.weights, self.model.biases
        hidden_sizes = [W.shape[1] for W in weights[:-1]]
        n_vars = self.nv + 2 * sum(hidden_sizes)

        var_lower, var_upper = np.zeros(n_vars), np.ones(n_vars)
        is_integer = np.zeros(n_vars, bool)
        is_integer[: self.nv] = True
        A_rows, b_values = [], []

        def add_constraint(row, rhs):  # row @ x <= rhs
            A_rows.append(row)
            b_values.append(rhs)

        # Layer 1 pre-activations, linear in the candidate binaries v
        W1 = weights[0]
        v_effect = (
            self.dZ @ W1
        )  # (n_candidates, H1): effect of each candidate on each neuron
        pre_const = self.z0 @ W1 + biases[0]  # value with no change
        pre_rows = np.zeros((W1.shape[1], n_vars))
        pre_rows[:, : self.nv] = v_effect.T
        # bounds: each variable picks one candidate, so add up its smallest / largest effect
        pre_low = pre_const + sum(v_effect[idx].min(axis=0) for idx in self.groups)
        pre_high = pre_const + sum(v_effect[idx].max(axis=0) for idx in self.groups)

        next_col = self.nv
        for layer, H in enumerate(hidden_sizes):
            h_cols = np.arange(next_col, next_col + H)
            on_cols = np.arange(next_col + H, next_col + 2 * H)
            next_col += 2 * H

            for i in range(H):
                pre, const, low, high = (
                    pre_rows[i],
                    pre_const[i],
                    pre_low[i],
                    pre_high[i],
                )
                h, on = h_cols[i], on_cols[i]
                is_integer[on] = True
                var_upper[h] = max(high, 0.0)  # 0 <= h <= largest possible output
                if high <= 0:  # neuron can never turn on
                    var_upper[on] = 0.0
                elif low >= 0:  # neuron is always on
                    var_lower[on] = 1.0

                # h = max(0, a) as linear constraints (big-M)
                row = pre.copy()
                row[h] -= 1.0
                add_constraint(row, -const)  # a <= h
                row = -pre
                row[h] += 1.0
                row[on] -= low
                add_constraint(row, const - low)  # h <= a - low * (1 - on)
                row = np.zeros(n_vars)
                row[h] = 1.0
                row[on] = -high
                add_constraint(row, 0.0)  # h <= high * on

            last_h_cols = h_cols
            # next layer's pre-activations are linear in this layer's outputs h
            if layer + 1 < len(hidden_sizes):
                W = weights[layer + 1]
                pre_const = biases[layer + 1]
                pre_rows = np.zeros((W.shape[1], n_vars))
                pre_rows[:, h_cols] = W.T
                # interval arithmetic: each h lies in [max(low, 0), max(high, 0)]
                h_low, h_high = np.maximum(pre_low, 0), np.maximum(pre_high, 0)
                pre_low = pre_const + np.minimum(
                    W * h_low[:, None], W * h_high[:, None]
                ).sum(axis=0)
                pre_high = pre_const + np.maximum(
                    W * h_low[:, None], W * h_high[:, None]
                ).sum(axis=0)

        # approval: w_out @ h_last + b_out >= eps   ->   -w_out @ h_last <= b_out - eps
        row = np.zeros(n_vars)
        row[last_h_cols] = -weights[-1].ravel()
        add_constraint(row, float(biases[-1][0]) - self.eps)

        A_eq, b_eq = self._one_hot_rows(n_vars)
        cost = np.zeros(n_vars)
        cost[: self.nv] = self.c_v
        return MILP(
            c=cost,
            A_upper_bound=np.array(A_rows),
            b_upper_bound=np.array(b_values),
            A_eq=A_eq,
            b_eq=b_eq,
            lower_bound=var_lower,
            upper_bound=var_upper,
            integer=is_integer,
            groups=self.groups,
        )

    def z_of(self, choice) -> np.ndarray:
        """Standardized model input when design variable j takes candidate choice[j]."""
        return self.z0 + sum(self.dZ[idx[k]] for idx, k in zip(self.groups, choice))

    def encode(self, choice) -> np.ndarray:
        """Full MILP vector of a choice (hidden activations and on/off binaries included).
        Used to hand the warm start to branch and bound."""
        x = np.zeros(self.nv)
        for idx, k in zip(self.groups, choice):
            x[idx[k]] = 1.0
        if isinstance(self.model, ReLUNet):
            h, parts = self.z_of(choice), [x]
            for W, b in zip(self.model.weights[:-1], self.model.biases[:-1]):
                a = h @ W + b
                h = np.maximum(0.0, a)
                parts += [h, (a > 0).astype(float)]
            x = np.concatenate(parts)
        return x

    def decode(self, x) -> list[int]:
        """Which candidate each design variable chose in a MILP solution."""
        return [int(np.argmax(x[idx])) for idx in self.groups]

    def _choice_cost(self, choice) -> float:
        return float(sum(self.costs[v][k] for v, k in zip(DESIGN_VARS, choice)))

    def values(self, choice) -> dict:
        return {v: int(self.cands[v][k]) for v, k in zip(DESIGN_VARS, choice)}

    def true_logit(self, choice) -> float:
        """The real model's logit at the choice, independent of the MILP."""
        return float(self.model.logit(self.z_of(choice)[None])[0])

    def check(self, choice) -> bool:
        """The choice is approved by the real model and respects direction and bounds."""
        vals = self.values(choice)
        for v, x1 in vals.items():
            x0 = self.x0[v]
            if DIRECTION[v] * (x1 - x0) < 0:
                return False
            if x1 != x0 and not (
                self.cost.lower_bound[v] <= x1 <= self.cost.upper_bound[v]
            ):
                return False
        return self.true_logit(choice) >= 0

    def warm_start(self):
        """Cheapest change of a single design variable that the real model approves.
        Returns (choice, cost) or None. Used as the initial incumbent of branch and bound.
        """
        best = None
        base = [0] * len(DESIGN_VARS)
        for j, idx in enumerate(self.groups):
            Z = self.z0 + self.dZ[idx]
            ok = np.flatnonzero(self.model.logit(Z) >= self.eps)
            if len(ok) == 0:
                continue
            k = int(ok[np.argmin(self.costs[DESIGN_VARS[j]][ok])])
            choice = base.copy()
            choice[j] = k
            cst = self._choice_cost(choice)
            if best is None or cst < best[1]:
                best = (choice, cst)
        return best
