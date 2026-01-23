# src/bave/training/trainer_adv.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class TrainConfig:
    """
    Training configuration for BaVE.

    All parameters are explicitly declared to ensure reproducibility.
    """
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 200
    batch_size: int = 256
    grad_clip: float = 5.0
    beta_kl: float = 1.0
    gamma_adv: float = 1.0
    grl_lambda_max: float = 1.0
    grl_warmup_epochs: int = 20
    use_amp: bool = True
    num_workers: int = 2
    pin_memory: bool = True
    device: Optional[str] = None


class MicrobiomeDataset(Dataset):
    """
    Dataset wrapper enabling scalable minibatch training.

    Provides:
      - counts: (N, P)
      - log_library_size: (N,)
      - batch_id: (N,)

    No phenotype labels are required (unsupervised correction).
    """

    def __init__(self, counts: torch.Tensor, log_library_size: torch.Tensor, batch_id: torch.Tensor) -> None:
        if counts.dim() != 2:
            raise ValueError("counts must be (N, P)")
        if log_library_size.dim() != 1 or log_library_size.shape[0] != counts.shape[0]:
            raise ValueError("log_library_size must be (N,)")
        if batch_id.dim() != 1 or batch_id.shape[0] != counts.shape[0]:
            raise ValueError("batch_id must be (N,)")

        self.counts = counts
        self.log_library_size = log_library_size
        self.batch_id = batch_id.long()

    def __len__(self) -> int:
        return self.counts.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.counts[idx], self.log_library_size[idx], self.batch_id[idx]


class TrainerAdv:
    """
    Adversarial trainer for BaVE.

    Key design:
    - Scalable: minibatch training via DataLoader
    - Unsupervised: no phenotype labels required
    - Supports AMP on CUDA
    """

    def __init__(self, model: torch.nn.Module, config: TrainConfig) -> None:
        self.model = model
        self.cfg = config

        device = config.device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.model.to(self.device)

        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )

        self.scaler = torch.cuda.amp.GradScaler(enabled=self.cfg.use_amp and self.device.type == "cuda")

    def _grl_lambda(self, epoch: int) -> float:
        """
        Linear warmup for GRL strength.
        """
        if self.cfg.grl_warmup_epochs <= 0:
            return self.cfg.grl_lambda_max
        t = min(max(epoch, 0), self.cfg.grl_warmup_epochs) / float(self.cfg.grl_warmup_epochs)
        return float(t * self.cfg.grl_lambda_max)

    def fit(self, dataset: Dataset) -> Dict[str, float]:
        """
        Main training loop.

        Returns:
            history: dict with average loss components from final epoch
        """
        dl = DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            pin_memory=self.cfg.pin_memory and self.device.type == "cuda",
            drop_last=False,
        )

        history = {
            "loss_total": 0.0,
            "loss_nll": 0.0,
            "loss_kl": 0.0,
            "loss_adv": 0.0,
        }

        for epoch in range(self.cfg.max_epochs):
            self.model.train()
            grl_lambda = self._grl_lambda(epoch)

            totals = {k: 0.0 for k in history.keys()}
            n_batches = 0

            for x, log_lib, b in dl:
                x = x.to(self.device, non_blocking=True)
                log_lib = log_lib.to(self.device, non_blocking=True)
                b = b.to(self.device, non_blocking=True)

                self.opt.zero_grad(set_to_none=True)

                with torch.cuda.amp.autocast(enabled=self.cfg.use_amp and self.device.type == "cuda"):
                    losses = self.model.compute_losses(
                        x_counts=x,
                        log_library_size=log_lib,
                        batch_ids=b,
                        grl_lambda=grl_lambda,
                        beta_kl=self.cfg.beta_kl,
                        gamma_adv=self.cfg.gamma_adv,
                    )
                    loss = losses["loss_total"]

                # Backprop
                self.scaler.scale(loss).backward()

                # Gradient clipping for stability
                if self.cfg.grad_clip and self.cfg.grad_clip > 0:
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)

                self.scaler.step(self.opt)
                self.scaler.update()

                for k in totals:
                    totals[k] += float(losses[k].detach().cpu().item())
                n_batches += 1

            for k in totals:
                history[k] = totals[k] / max(n_batches, 1)

        return history
