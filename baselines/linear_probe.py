from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class Probe:
    mean: Tensor
    std: Tensor
    w: Tensor
    b: Tensor

    def logits(self, acts: Tensor) -> Tensor:
        return ((acts.double() - self.mean) / self.std) @ self.w + self.b

    def direction(self) -> Tensor:
        # The probe reads w . (x - mean) / std, i.e. the activation-space direction w / std. That,
        # not w, is what gets ablated: w lives in standardized coordinates.
        d = self.w / self.std
        return (d / d.norm()).float()


def fit_probe(acts: Tensor, plural: Tensor, l2: float, steps: int) -> Probe:
    # Standardize first: GPT-2's residual stream has a handful of dimensions with magnitudes ~100x
    # the rest, and an unstandardized L2 probe would load almost entirely on them.
    x = acts.double()
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    z = (x - mean) / std
    y = plural.double()
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z @ w + b, y) + l2 * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return Probe(mean, std, w.detach(), b.detach())


def probe_accuracy(probe: Probe, acts: Tensor, plural: Tensor) -> float:
    return ((probe.logits(acts) > 0) == plural).double().mean().item()
