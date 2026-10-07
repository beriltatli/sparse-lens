from collections.abc import Sequence

import torch
from torch import Tensor

from patch.harness import Patch


def unit(v: Tensor) -> Tensor:
    return v / v.norm().clamp_min(1e-12)


def set_projection(u: Tensor, value: float | Tensor, positions: Sequence[int] | slice) -> Patch:
    # x <- x + (value - x.u) u at the given positions: the component along u becomes `value`,
    # everything orthogonal to u is untouched. `value` is a scalar (mean ablation) or a
    # (batch, n_positions) tensor (projection patching from a partner run). u must be unit norm.
    def apply(acts: Tensor) -> Tensor:
        uu = u.to(acts.device, acts.dtype)
        out = acts.clone()
        sel = out[:, positions]
        target = value.to(acts.device, acts.dtype) if isinstance(value, Tensor) else value
        out[:, positions] = sel + (target - sel @ uu)[..., None] * uu
        return out

    return apply


def projection_from(u: Tensor, source_acts: Tensor, positions: Sequence[int] | slice) -> Patch:
    # Sufficiency patch: give the target run the partner run's coordinate along u, nothing else.
    return set_projection(u, source_acts[:, positions] @ u.to(source_acts.device, source_acts.dtype), positions)
