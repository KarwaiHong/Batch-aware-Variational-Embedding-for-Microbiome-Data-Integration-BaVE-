from __future__ import annotations
import json
from typing import Any, Dict
import numpy as np


def compute_basic_qc(payload: Dict[str, Any]) -> str:
    counts = payload["counts"].to_numpy(dtype=float)
    lib = counts.sum(axis=1)
    res = {
        "n_samples": int(counts.shape[0]),
        "n_features": int(counts.shape[1]),
        "library_size_min": float(np.min(lib)),
        "library_size_median": float(np.median(lib)),
        "library_size_max": float(np.max(lib)),
        "train_history": payload["history"],
    }
    return json.dumps(res, indent=2)
