from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import torch


def save_run(
    outdir: Path,
    config: Dict[str, Any],
    counts: pd.DataFrame,
    metadata: pd.DataFrame,
    batch_categories: list[str],
    train_history: Dict[str, float],
    model: torch.nn.Module,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    (outdir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (outdir / "train_history.json").write_text(json.dumps(train_history, indent=2), encoding="utf-8")
    (outdir / "batch_categories.json").write_text(json.dumps(batch_categories, indent=2), encoding="utf-8")

    counts.to_csv(outdir / "counts.filtered.tsv", sep="\t")
    metadata.to_csv(outdir / "metadata.aligned.tsv", sep="\t", index=False)

    torch.save(model.state_dict(), outdir / "model.pt")


def load_run(run_dir: Path) -> Dict[str, Any]:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    hist = json.loads((run_dir / "train_history.json").read_text(encoding="utf-8"))
    batches = json.loads((run_dir / "batch_categories.json").read_text(encoding="utf-8"))
    counts = pd.read_csv(run_dir / "counts.filtered.tsv", sep="\t", index_col=0)
    meta = pd.read_csv(run_dir / "metadata.aligned.tsv", sep="\t")

    return {
        "run_dir": str(run_dir),
        "config": cfg,
        "history": hist,
        "batch_categories": batches,
        "counts": counts,
        "metadata": meta,
        "model_state_path": str(run_dir / "model.pt"),
    }


def export_outputs(payload: Dict[str, Any], outdir: Path) -> None:
    # This function is intentionally conservative: export inputs and training summary.
    # Extension points: export latents, composition, reconstructed means.
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "train_history.json").write_text(json.dumps(payload["history"], indent=2), encoding="utf-8")
    payload["counts"].to_csv(outdir / "counts.filtered.tsv", sep="\t")
    payload["metadata"].to_csv(outdir / "metadata.aligned.tsv", sep="\t", index=False)
