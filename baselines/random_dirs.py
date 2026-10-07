import torch
from torch import Tensor


def random_directions(n: int, d: int, seed: int) -> Tensor:
    # Isotropic unit vectors, matched in norm to the unit directions they control for. Known blind
    # spot: GPT-2's residual stream is strongly anisotropic, so an isotropic direction mostly lands
    # where activations barely vary and is a weak null. PC1 is the strong comparison for damage.
    g = torch.randn(n, d, generator=torch.Generator().manual_seed(seed))
    return g / g.norm(dim=1, keepdim=True)
