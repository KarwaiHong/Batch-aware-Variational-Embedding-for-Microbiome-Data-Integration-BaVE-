from __future__ import annotations
import pandas as pd


def extract_covariates(meta: pd.DataFrame, covariate_cols: list[str]) -> pd.DataFrame:
    if not covariate_cols:
        return pd.DataFrame(index=meta.index)
    missing = [c for c in covariate_cols if c not in meta.columns]
    if missing:
        raise ValueError(f"Missing covariate columns: {missing}")
    return meta[covariate_cols].copy()
