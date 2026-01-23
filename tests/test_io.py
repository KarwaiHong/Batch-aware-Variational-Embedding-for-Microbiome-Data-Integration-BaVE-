from pathlib import Path
from bave.io.loaders import load_counts_tsv, load_metadata_tsv


def test_load_example_files():
    X = load_counts_tsv(Path("data/example/counts.tsv"))
    M = load_metadata_tsv(Path("data/example/metadata.tsv"))
    assert X.shape[0] == 4
    assert M.shape[0] == 4
