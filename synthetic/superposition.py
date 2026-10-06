from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class SyntheticBatch:
    acts: Tensor        # (batch, d) observed activations
    coeffs: Tensor      # (batch, n_true) ground-truth feature magnitudes, zero when inactive


class SuperpositionGenerator:
    def __init__(
        self,
        d: int,
        n_true: int,
        p_min: float,
        p_max: float,
        noise_std: float,
        seed: int,
    ) -> None:
        self.gen = torch.Generator().manual_seed(seed)
        dirs = torch.randn(n_true, d, generator=self.gen)
        self.directions = dirs / dirs.norm(dim=1, keepdim=True)
        log_p = torch.empty(n_true).uniform_(torch.log(torch.tensor(p_min)).item(),
                                              torch.log(torch.tensor(p_max)).item(), generator=self.gen)
        self.probs = log_p.exp()
        self.noise_std = noise_std

    @property
    def expected_l0(self) -> float:
        return self.probs.sum().item()

    def sample(self, batch_size: int) -> SyntheticBatch:
        active = torch.rand(batch_size, len(self.probs), generator=self.gen) < self.probs
        # Uniform(0, 1] rather than constant magnitudes: shrinkage is only measurable when the
        # true coefficient varies.
        mags = 1.0 - torch.rand(batch_size, len(self.probs), generator=self.gen)
        coeffs = active * mags
        acts = coeffs @ self.directions
        acts = acts + self.noise_std * torch.randn(acts.shape, generator=self.gen)
        return SyntheticBatch(acts=acts, coeffs=coeffs)
