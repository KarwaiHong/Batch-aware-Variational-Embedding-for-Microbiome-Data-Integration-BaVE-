# src/bave/model/bave_adv.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .grl import GradientReversal
from .zinb import ZINBCompositional
from .losses import kl_normal_standard
from .components import MLP


@dataclass
class BaVEOutputs:
    z_bio: torch.Tensor
    z_batch: torch.Tensor
    mu_bio: torch.Tensor
    logvar_bio: torch.Tensor
    mu_batch: torch.Tensor
    logvar_batch: torch.Tensor
    eta: torch.Tensor
    pi: torch.Tensor
    mu_counts: torch.Tensor
    theta: torch.Tensor
    dropout_logits: torch.Tensor
    batch_logits: torch.Tensor


class GaussianEncoder(nn.Module):
    """
    Nonlinear amortized encoder producing mean/logvar for diagonal Gaussian latents.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Tuple[int, ...],
        latent_dim: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.backbone = MLP(
            in_dim=in_dim,
            hidden_dims=hidden_dims,
            out_dim=2 * latent_dim,
            dropout=dropout,
            activation=activation,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        mu = h[..., : self.latent_dim]
        logvar = h[..., self.latent_dim :]
        logvar = torch.clamp(logvar, min=-12.0, max=6.0)
        return mu, logvar


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


class BaVEAdv(nn.Module):
    """
    BaVE adversarial VAE for microbiome batch effect correction.

    Properties guaranteed by construction:
    - Unsupervised: no phenotype labels used; only batch labels for invariance objective
    - Nonlinear: MLP encoder/decoder/discriminator
    - Compositional-aware: decoder predicts simplex composition pi via softmax;
      mean counts = library_size * pi (explicit library-size offset)
    - Scalable: supports minibatch training; no O(N^2) components

    Inputs:
      x_counts: (N, P) nonnegative count matrix (float/int ok)
      log_library_size: (N,) log(total counts per sample), used as offset

    The model learns:
      z_bio: batch-invariant biological embedding
      z_batch: batch embedding (captures technical variation)
    """

    def __init__(
        self,
        n_features: int,
        n_batches: int,
        z_bio_dim: int = 32,
        z_batch_dim: int = 8,
        enc_hidden: Tuple[int, ...] = (256, 128),
        dec_hidden: Tuple[int, ...] = (128, 256),
        disc_hidden: Tuple[int, ...] = (128, 64),
        dropout: float = 0.1,
        activation: str = "gelu",
        share_dispersion_across_samples: bool = True,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.n_batches = n_batches
        self.z_bio_dim = z_bio_dim
        self.z_batch_dim = z_batch_dim
        self.share_dispersion = share_dispersion_across_samples

        # Encoders operate on log1p(counts) to stabilize inference
        self.encoder_bio = GaussianEncoder(
            in_dim=n_features,
            hidden_dims=enc_hidden,
            latent_dim=z_bio_dim,
            dropout=dropout,
            activation=activation,
        )
        self.encoder_batch = GaussianEncoder(
            in_dim=n_features,
            hidden_dims=enc_hidden,
            latent_dim=z_batch_dim,
            dropout=dropout,
            activation=activation,
        )

        # Decoder: logits for simplex composition + dropout logits for ZI
        self.decoder_eta = MLP(
            in_dim=z_bio_dim + z_batch_dim,
            hidden_dims=dec_hidden,
            out_dim=n_features,
            dropout=dropout,
            activation=activation,
        )
        self.decoder_dropout = MLP(
            in_dim=z_bio_dim + z_batch_dim,
            hidden_dims=dec_hidden,
            out_dim=n_features,
            dropout=dropout,
            activation=activation,
        )

        # Feature-wise dispersion; positive via softplus
        self._theta_unconstrained = nn.Parameter(torch.zeros(n_features))

        # Adversarial discriminator on z_bio for batch invariance (GRL)
        self.grl = GradientReversal(lambda_=1.0)
        self.batch_discriminator = MLP(
            in_dim=z_bio_dim,
            hidden_dims=disc_hidden,
            out_dim=n_batches,
            dropout=dropout,
            activation=activation,
        )

        self.lik = ZINBCompositional()

    def set_grl_lambda(self, value: float) -> None:
        self.grl.lambda_ = float(value)

    def forward(self, x_counts: torch.Tensor, log_library_size: torch.Tensor) -> BaVEOutputs:
        if x_counts.dim() != 2:
            raise ValueError("x_counts must be 2D (N, P)")
        if log_library_size.dim() != 1 or log_library_size.shape[0] != x_counts.shape[0]:
            raise ValueError("log_library_size must be 1D of shape (N,)")

        x_feat = torch.log1p(x_counts)

        mu_bio, logvar_bio = self.encoder_bio(x_feat)
        mu_batch, logvar_batch = self.encoder_batch(x_feat)

        z_bio = reparameterize(mu_bio, logvar_bio)
        z_batch = reparameterize(mu_batch, logvar_batch)

        z = torch.cat([z_bio, z_batch], dim=-1)

        eta = self.decoder_eta(z)            # (N, P)
        pi = F.softmax(eta, dim=-1)          # simplex composition

        lib = torch.exp(log_library_size).unsqueeze(-1)  # (N, 1)
        mu_counts = lib * pi

        dropout_logits = self.decoder_dropout(z)

        theta = F.softplus(self._theta_unconstrained) + 1e-4  # (P,)
        if not self.share_dispersion:
            theta = theta.unsqueeze(0).expand_as(mu_counts)

        batch_logits = self.batch_discriminator(self.grl(z_bio))

        return BaVEOutputs(
            z_bio=z_bio,
            z_batch=z_batch,
            mu_bio=mu_bio,
            logvar_bio=logvar_bio,
            mu_batch=mu_batch,
            logvar_batch=logvar_batch,
            eta=eta,
            pi=pi,
            mu_counts=mu_counts,
            theta=theta,
            dropout_logits=dropout_logits,
            batch_logits=batch_logits,
        )

    def compute_losses(
        self,
        x_counts: torch.Tensor,
        log_library_size: torch.Tensor,
        batch_ids: torch.Tensor,
        grl_lambda: float = 1.0,
        beta_kl: float = 1.0,
        gamma_adv: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Computes loss components for a single minibatch.
        """
        self.set_grl_lambda(grl_lambda)
        out = self.forward(x_counts=x_counts, log_library_size=log_library_size)

        nll = self.lik.nll(
            x=x_counts,
            mu=out.mu_counts,
            theta=out.theta,
            dropout_logits=out.dropout_logits,
            reduction="mean",
        )

        kl_bio = kl_normal_standard(out.mu_bio, out.logvar_bio, reduction="mean")
        kl_batch = kl_normal_standard(out.mu_batch, out.logvar_batch, reduction="mean")
        kl = kl_bio + kl_batch

        if batch_ids.dim() != 1:
            batch_ids = batch_ids.view(-1)
        adv = F.cross_entropy(out.batch_logits, batch_ids)

        loss_total = nll + beta_kl * kl + gamma_adv * adv

        return {
            "loss_total": loss_total,
            "loss_nll": nll,
            "loss_kl": kl,
            "loss_kl_bio": kl_bio,
            "loss_kl_batch": kl_batch,
            "loss_adv": adv,
        }
