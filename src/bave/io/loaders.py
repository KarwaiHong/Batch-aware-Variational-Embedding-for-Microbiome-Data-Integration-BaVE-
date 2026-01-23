from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_counts_tsv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    if df.shape[1] < 2:
        raise ValueError("counts.tsv must have sample_id column + at least 1 feature column")
    df = df.set_index(df.columns[0])
    return df


def load_metadata_tsv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    if df.shape[1] < 2:
        raise ValueError("metadata.tsv must have at least sample_id and batch columns")
    return df
