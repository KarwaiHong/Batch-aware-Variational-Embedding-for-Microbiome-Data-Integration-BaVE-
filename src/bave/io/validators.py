from __future__ import annotations

from typing import Any, Dict, List
import pandas as pd


def validate_inputs(X: pd.DataFrame, M: pd.DataFrame, cfg: Dict[str, Any], raise_on_error: bool = False):
    report: List[Dict[str, str]] = []

    sid = cfg["data"]["sample_id_col"]
    bcol = cfg["data"]["batch_col"]

    def add(check: str, ok: bool, details: str):
        report.append({"check": check, "status": "OK" if ok else "ERROR", "details": details})

    add("Counts matrix shape", X.shape[0] > 1 and X.shape[1] > 0, f"{X.shape[0]} samples, {X.shape[1]} features")

    ok_meta_cols = sid in M.columns and bcol in M.columns
    add("Metadata columns", ok_meta_cols, f"Required: {sid}, {bcol}")

    if ok_meta_cols:
        sample_ids = set(X.index.astype(str))
        meta_ids = set(M[sid].astype(str))
        overlap = len(sample_ids.intersection(meta_ids))
        add("Sample ID overlap", overlap == len(sample_ids), f"Counts samples: {len(sample_ids)}, overlap: {overlap}")

        n_batches = M[bcol].astype(str).nunique()
        add("Batch cardinality", n_batches >= 2, f"{n_batches} unique batches")

    # value checks
    ok_nonneg = (X.values >= 0).all()
    add("Non-negative counts", ok_nonneg, "All counts must be >= 0")

    if raise_on_error:
        errors = [r for r in report if r["status"] == "ERROR"]
        if errors:
            msgs = "\n".join([f"{e['check']}: {e['details']}" for e in errors])
            raise ValueError(f"Input validation failed:\n{msgs}")
    return report
