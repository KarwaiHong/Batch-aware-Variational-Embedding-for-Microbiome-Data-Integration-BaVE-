from __future__ import annotations
import torch
import torch.nn.functional as F


class ZINBCompositional:
    @staticmethod
    def _nb_log_prob(x: torch.Tensor, mu: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        x = torch.clamp(x, min=0.0)
        if theta.dim() == 1:
            theta_ = theta.unsqueeze(0).expand_as(mu)
        else:
            theta_ = theta
        log_theta_mu = torch.log(theta_ + mu + eps)
        lgamma_term = torch.lgamma(x + theta_) - torch.lgamma(theta_) - torch.lgamma(x + 1.0)
        log_p = (
            lgamma_term
            + theta_ * (torch.log(theta_ + eps) - log_theta_mu)
            + x * (torch.log(mu + eps) - log_theta_mu)
        )
        return log_p

    def nll(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        theta: torch.Tensor,
        dropout_logits: torch.Tensor,
        reduction: str = "mean",
    ) -> torch.Tensor:
        if x.shape != mu.shape:
            raise ValueError(f"x and mu must have same shape, got {x.shape} vs {mu.shape}")
        if dropout_logits.shape != x.shape:
            raise ValueError("dropout_logits must have shape (N, P)")

        pi0 = torch.sigmoid(dropout_logits)
        nb_log_prob = self._nb_log_prob(x, mu, theta)

        eps = 1e-8
        is_zero = (x < 0.5)
        log_pi0 = torch.log(pi0 + eps)
        log_1m_pi0 = torch.log(1.0 - pi0 + eps)

        nb_log_prob_zero = self._nb_log_prob(torch.zeros_like(x), mu, theta)
        log_prob_zero = torch.logaddexp(log_pi0, log_1m_pi0 + nb_log_prob_zero)
        log_prob_nonzero = log_1m_pi0 + nb_log_prob

        log_prob = torch.where(is_zero, log_prob_zero, log_prob_nonzero)
        nll = -log_prob.sum(dim=-1)
        if reduction == "mean":
            return nll.mean()
        if reduction == "sum":
            return nll.sum()
        raise ValueError("reduction must be 'mean' or 'sum'")
