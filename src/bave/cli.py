from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from bave.io.loaders import load_counts_tsv, load_metadata_tsv
from bave.io.validators import validate_inputs
from bave.utils.config import load_config
from bave.utils.seed import set_global_seed
from bave.utils.logging import configure_logging
from bave.preprocessing.filtering import basic_filter_counts
from bave.preprocessing.size_factors import compute_size_factors
from bave.training.trainer_adv import MicrobiomeDataset, TrainerAdv, TrainConfig
from bave.model.bave_adv import BaVEAdv
from bave.evaluation.export import save_run, load_run, export_outputs
from bave.training.metrics import compute_basic_qc


app = typer.Typer(help="BaVE CLI: validate/train/qc/export")
console = Console()


@app.command()
def validate(
    counts: Path = typer.Option(..., help="Counts TSV (samples x features)"),
    meta: Path = typer.Option(..., help="Metadata TSV (must include sample_id and batch)"),
    config: Path = typer.Option(..., help="YAML config"),
) -> None:
    cfg = load_config(config)
    X = load_counts_tsv(counts)
    M = load_metadata_tsv(meta)
    report = validate_inputs(X, M, cfg)
    table = Table(title="BaVE Validation")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Details")
    for r in report:
        table.add_row(r["check"], r["status"], r["details"])
    console.print(table)
    # Fail hard if any error
    errors = [r for r in report if r["status"] == "ERROR"]
    if errors:
        raise typer.Exit(code=2)


@app.command()
def train(
    counts: Path = typer.Option(...),
    meta: Path = typer.Option(...),
    outdir: Path = typer.Option(..., help="Output directory"),
    config: Path = typer.Option(...),
    device: Optional[str] = typer.Option(None, help="cpu/cuda, default auto"),
) -> None:
    cfg = load_config(config)
    outdir.mkdir(parents=True, exist_ok=True)
    configure_logging(outdir / "train.log")

    set_global_seed(int(cfg["training"].get("seed", 0)))

    X = load_counts_tsv(counts)
    M = load_metadata_tsv(meta)
    validate_inputs(X, M, cfg, raise_on_error=True)

    # Basic filtering
    Xf = basic_filter_counts(X, feature_min_total=int(cfg["data"].get("feature_min_total", 0)))

    # Batch ids
    sample_id_col = cfg["data"]["sample_id_col"]
    batch_col = cfg["data"]["batch_col"]
    M = M.set_index(sample_id_col).loc[Xf.index]
    batch_categories = sorted(M[batch_col].astype(str).unique().tolist())
    batch_to_id = {b: i for i, b in enumerate(batch_categories)}
    batch_id = M[batch_col].astype(str).map(batch_to_id).astype(int)

    # Size factors / log library size
    counts_tensor = Xf.to_numpy(dtype="float32")
    import torch
    counts_t = torch.from_numpy(counts_tensor)
    sf_res = compute_size_factors(counts_t, method="library")
    log_lib = sf_res.log_library_size

    # Model
    n_features = counts_t.shape[1]
    n_batches = len(batch_categories)
    model = BaVEAdv(
        n_features=n_features,
        n_batches=n_batches,
        z_bio_dim=int(cfg["model"].get("z_bio_dim", 32)),
        z_batch_dim=int(cfg["model"].get("z_batch_dim", 8)),
        enc_hidden=tuple(cfg["model"].get("enc_hidden", [256, 128])),
        dec_hidden=tuple(cfg["model"].get("dec_hidden", [128, 256])),
        disc_hidden=tuple(cfg["model"].get("disc_hidden", [128, 64])),
        dropout=float(cfg["model"].get("dropout", 0.1)),
        activation=str(cfg["model"].get("activation", "gelu")),
        share_dispersion_across_samples=bool(cfg["model"].get("share_dispersion_across_samples", True)),
    )

    # Training config
    tcfg = TrainConfig(
        lr=float(cfg["training"].get("lr", 1e-3)),
        weight_decay=float(cfg["training"].get("weight_decay", 1e-4)),
        max_epochs=int(cfg["training"].get("max_epochs", 200)),
        batch_size=int(cfg["training"].get("batch_size", 256)),
        grad_clip=float(cfg["training"].get("grad_clip", 5.0)),
        beta_kl=float(cfg["training"].get("beta_kl", 1.0)),
        gamma_adv=float(cfg["training"].get("gamma_adv", 1.0)),
        grl_lambda_max=float(cfg["training"].get("grl_lambda_max", 1.0)),
        grl_warmup_epochs=int(cfg["training"].get("grl_warmup_epochs", 20)),
        use_amp=bool(cfg["training"].get("use_amp", True)),
        num_workers=int(cfg["training"].get("num_workers", 2)),
        device=device,
    )

    dataset = MicrobiomeDataset(
        counts=counts_t,
        log_library_size=log_lib,
        batch_id=torch.tensor(batch_id.to_numpy(), dtype=torch.long),
    )

    trainer = TrainerAdv(model=model, config=tcfg)
    history = trainer.fit(dataset)

    save_run(
        outdir=outdir,
        config=cfg,
        counts=Xf,
        metadata=M.reset_index(),
        batch_categories=batch_categories,
        train_history=history,
        model=model,
    )
    console.print(f"Training finished. Run saved to: {outdir}")


@app.command()
def qc(
    run: Path = typer.Option(..., help="Trained run directory"),
    outdir: Path = typer.Option(..., help="QC output directory"),
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    payload = load_run(run)
    qc_res = compute_basic_qc(payload)
    (outdir / "qc.json").write_text(qc_res, encoding="utf-8")
    console.print(f"QC written to: {outdir / 'qc.json'}")


@app.command()
def export(
    run: Path = typer.Option(..., help="Trained run directory"),
    outdir: Path = typer.Option(..., help="Export output directory"),
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    payload = load_run(run)
    export_outputs(payload, outdir)
    console.print(f"Export written to: {outdir}")


if __name__ == "__main__":
    app()
