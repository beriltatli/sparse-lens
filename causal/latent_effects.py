from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from patch.harness import Patch
from sae.model import SAE


@dataclass
class ScaledSAE:
    # The SAE is trained on x * scale (mean norm sqrt(d)); edits are made in raw residual units.
    sae: SAE
    scale: float

    def encode(self, x: Tensor) -> Tensor:
        return self.sae.encode(x * self.scale)

    def reconstruct(self, x: Tensor) -> Tensor:
        return self.sae(x * self.scale)[0] / self.scale


@dataclass
class LatentSet:
    # Edits only the chosen latents' contributions: x + sum_j (target_j - a_j(x)) W_dec[j] / scale.
    # The SAE's reconstruction error stays in place, so an effect is never just the error's removal.
    name: str
    sae: ScaledSAE
    idx: Tensor        # latent indices
    mu: Tensor         # ablation value per chosen latent

    def _set(self, target: Tensor, positions: Sequence[int] | slice) -> Patch:
        def apply(acts: Tensor) -> Tensor:
            out = acts.clone()
            sel = out[:, positions]
            idx = self.idx.to(acts.device)
            delta = target.to(acts.device, acts.dtype) - self.sae.encode(sel)[..., idx]
            out[:, positions] = sel + delta @ self.sae.sae.W_dec[idx] / self.sae.scale
            return out

        return apply

    @torch.no_grad()
    def ablate(self, positions: Sequence[int] | slice) -> Patch:
        return self._set(self.mu, positions)

    @torch.no_grad()
    def patch_from(self, src_acts: Tensor, positions: Sequence[int] | slice) -> Patch:
        return self._set(self.sae.encode(src_acts[:, positions])[..., self.idx.to(src_acts.device)], positions)


@dataclass
class FullResidual:
    # Ceiling for any edit at this site and position: take the partner's (or mean) residual whole.
    name: str
    mu: Tensor

    def ablate(self, positions: Sequence[int] | slice) -> Patch:
        def apply(acts: Tensor) -> Tensor:
            out = acts.clone()
            out[:, positions] = self.mu.to(acts.device, acts.dtype)
            return out

        return apply

    def patch_from(self, src_acts: Tensor, positions: Sequence[int] | slice) -> Patch:
        def apply(acts: Tensor) -> Tensor:
            out = acts.clone()
            out[:, positions] = src_acts[:, positions]
            return out

        return apply
