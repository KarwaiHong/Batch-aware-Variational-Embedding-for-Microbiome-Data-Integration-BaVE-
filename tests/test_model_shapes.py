import torch
from bave.model.bave_adv import BaVEAdv


def test_forward_shapes():
    N, P, B = 8, 20, 3
    model = BaVEAdv(n_features=P, n_batches=B)
    x = torch.poisson(torch.ones(N, P) * 2.0)
    log_lib = torch.log(x.sum(dim=1).clamp(min=1.0))
    out = model(x_counts=x, log_library_size=log_lib)
    assert out.pi.shape == (N, P)
    assert out.mu_counts.shape == (N, P)
    assert out.batch_logits.shape == (N, B)
    # simplex check
    s = out.pi.sum(dim=1)
    assert torch.allclose(s, torch.ones_like(s), atol=1e-4)
