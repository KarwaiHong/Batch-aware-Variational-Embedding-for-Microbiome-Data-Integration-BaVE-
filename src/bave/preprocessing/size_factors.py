from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import torch


@dataclass
class SizeFactorResult:
    library_size: torch.Tensor
    log_library_size: torch.Tensor
    size_factor: torch.Tensor


def compute_library_size(counts: torch.Tensor, min_lib: float = 1.0) -> torch.Tensor:
    if counts.dim() != 2:
        raise ValueError("counts must be (N, P)")
    lib = counts.sum(dim=1).float()
    lib = torch.clamp(lib, min=min_lib)
    return lib


def compute_size_factors(
    counts: torch.Tensor,
    method: Literal["library", "median_ratio"] = "library",
    eps: float = 1e-8,
) -> SizeFactorResult:
    lib = compute_library_size(counts)

    if method == "library":
        sf = lib / torch.median(lib)
        log_lib = torch.log(lib + eps)
        return SizeFactorResult(library_size=lib, log_library_size=log_lib, size_factor=sf)

    if method == "median_ratio":
        x = counts.float() + eps
        geom = torch.exp(torch.mean(torch.log(x), dim=0))
        ratios = x / (geom.unsqueeze(0) + eps)
        sf = torch.median(ratios, dim=1).values
        sf = torch.clamp(sf, min=eps)
        sf = sf / torch.median(sf)
        lib_proxy = sf * torch.median(lib)
        log_lib = torch.log(lib_proxy + eps)
        return SizeFactorResult(library_size=lib_proxy, log_library_size=log_lib, size_factor=sf)

    raise ValueError("method must be 'library' or 'median_ratio'")
