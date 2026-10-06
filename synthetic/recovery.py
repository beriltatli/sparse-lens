from dataclasses import dataclass

import torch
from torch import Tensor


def _unit(x: Tensor) -> Tensor:
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def max_cos(true_dirs: Tensor, learned_dirs: Tensor) -> Tensor:
    # Signed cosine, not absolute: SAE latents are non-negative, so a decoder row pointing at -v
    # cannot represent a feature that adds +v.
    return (_unit(true_dirs) @ _unit(learned_dirs).T).max(dim=1).values


@dataclass
class Recovery:
    mmcs: float               # Sharkey et al. 2022: mean over true features of max cos to any learned one
    n_found: int              # true features matched by some live latent above match_threshold
    n_true: int
    n_live: int
    n_unmatched_live: int     # live latents whose best true match is below threshold


def score_recovery(true_dirs: Tensor, decoder: Tensor, live: Tensor, match_threshold: float) -> Recovery:
    live_dec = decoder[live]
    cos = _unit(true_dirs) @ _unit(live_dec).T
    found = cos.max(dim=1).values > match_threshold
    latent_matched = cos.max(dim=0).values > match_threshold
    return Recovery(
        mmcs=max_cos(true_dirs, decoder).mean().item(),
        n_found=int(found.sum()),
        n_true=len(true_dirs),
        n_live=int(live.sum()),
        n_unmatched_live=int((~latent_matched).sum()),
    )
