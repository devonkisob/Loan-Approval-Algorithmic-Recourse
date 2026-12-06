"""
Dataset loading and the feature map shared by both classifiers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

LABEL = "loan_status"

DESIGN_VARS = ["annual_income", "savings_assets", "current_debt", "loan_amount", "credit_score"]
DESIGN_TRANSFORMS = {
    "annual_income": ("raw", "log1p"),
    "savings_assets": ("raw", "log1p"),
    "current_debt": ("raw", "log1p"),
    "loan_amount": ("raw", "log1p"),
    "credit_score": ("raw",),
}

IMMUTABLE_NUMERIC = ["age", "years_employed", "credit_history_years", "defaults_on_file",
                     "delinquencies_last_2yrs", "derogatory_marks"]
IMMUTABLE_LOG = ["years_employed", "credit_history_years"]
CATEGORICAL = ["occupation_status", "product_type", "loan_intent"]

_TRANSFORMS = {"raw": lambda v: v, "log1p": np.log1p}


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = DESIGN_VARS + IMMUTABLE_NUMERIC + CATEGORICAL + [LABEL]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns {missing}")
    df = df[cols].dropna().reset_index(drop=True)
    df[DESIGN_VARS] = df[DESIGN_VARS].round().astype(np.int64)
    df[LABEL] = df[LABEL].astype(int)
    return df


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 0):
    return train_test_split(np.arange(len(df)), test_size=test_size, random_state=seed,
                            stratify=df[LABEL])


class FeatureMap:
    """Raw applicant rows -> standardized model input Z."""

    def fit(self, df: pd.DataFrame) -> "FeatureMap":
        self.levels = {c: sorted(df[c].unique()) for c in CATEGORICAL}
        raw = self._unscaled(df)
        self.columns = list(raw.columns)
        self.scaler = StandardScaler().fit(raw.to_numpy(float))
        self.design_cols = {v: [self.columns.index(f"{v}:{t}") for t in DESIGN_TRANSFORMS[v]]
                            for v in DESIGN_VARS}
        return self

    def _unscaled(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = {}
        for v in DESIGN_VARS:
            for t in DESIGN_TRANSFORMS[v]:
                cols[f"{v}:{t}"] = _TRANSFORMS[t](df[v].to_numpy(float))
        for c in IMMUTABLE_NUMERIC:
            cols[c] = df[c].to_numpy(float)
        for c in IMMUTABLE_LOG:
            cols[f"{c}:log1p"] = np.log1p(df[c].to_numpy(float))
        for c in CATEGORICAL:
            for lvl in self.levels[c][1:]:                 # first level is the baseline
                cols[f"{c}={lvl}"] = (df[c] == lvl).to_numpy(float)
        return pd.DataFrame(cols, index=df.index)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(self._unscaled(df).to_numpy(float))

    def design_features(self, var: str, values) -> np.ndarray:
        """Standardized model columns of design variable `var` at each candidate value.
        Shape (len(values), len(self.design_cols[var]))."""
        v = np.asarray(values, float)
        idx = self.design_cols[var]
        raw = np.column_stack([_TRANSFORMS[t](v) for t in DESIGN_TRANSFORMS[var]])
        return (raw - self.scaler.mean_[idx]) / self.scaler.scale_[idx]
