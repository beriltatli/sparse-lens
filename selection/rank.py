import torch
from torch import Tensor


def dom_attribution(latents: Tensor, plural: Tensor, w_dec: Tensor, dom: Tensor, scale: float) -> Tensor:
    # Share of the plural-minus-singular mean difference each latent accounts for:
    # (mean a_j | plural - mean a_j | singular) * (W_dec[j] . dom) / (scale * |dom|^2).
    # Summed over latents this is 1 minus the share left in the SAE's reconstruction error, so the
    # scores are comparable across latents and need no threshold. Select split only.
    delta = latents[plural].mean(0) - latents[~plural].mean(0)
    return delta * (w_dec @ dom) / (scale * dom.pow(2).sum())


def random_active_sets(latents: Tensor, exclude: Tensor, size: int, n: int, seed: int) -> list[Tensor]:
    # Null for "any latent that is on here would do": drawn from latents that fire at this position
    # on the select split, weighted by mean activation so the null is not made of near-silent ones.
    w = latents.mean(0).clone()
    w[exclude] = 0.0
    size = min(size, int((w > 0).sum()))
    gen = torch.Generator().manual_seed(seed)
    return [torch.multinomial(w, size, replacement=False, generator=gen) for _ in range(n)]
