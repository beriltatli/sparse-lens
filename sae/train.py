from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import torch
from torch import Tensor

from sae.model import SAE, sae_loss


@dataclass
class TrainConfig:
    steps: int
    lr: float
    l1_coeff: float = 0.0
    l1_warmup_frac: float = 0.0
    dead_window_tokens: int = 1_000_000
    log_every: int = 100


@dataclass
class TrainLog:
    step: list[int] = field(default_factory=list)
    mse: list[float] = field(default_factory=list)
    l0_mean: list[float] = field(default_factory=list)
    live_frac: list[float] = field(default_factory=list)


def train_sae(
    sae: SAE,
    batches: Iterator[Tensor],
    cfg: TrainConfig,
    on_step: Callable[[int, SAE], None] | None = None,
) -> TrainLog:
    opt = torch.optim.Adam(sae.parameters(), lr=cfg.lr)
    log = TrainLog()
    # Every latent counts as live until it has gone a full window without firing, so live_frac
    # reads 1.0 for the first dead_window_tokens regardless of what is happening.
    tokens_since_fired = torch.zeros(sae.dict_size, dtype=torch.long, device=sae.W_dec.device)
    warmup = max(1, int(cfg.l1_warmup_frac * cfg.steps))
    first = next(batches)
    sae.init_b_dec(first)
    x = first
    for step in range(cfg.steps):
        if step > 0:
            x = next(batches)
        # Linear L1 warmup: full penalty from step 0 kills latents before they find a direction.
        l1_coeff = cfg.l1_coeff * min(1.0, (step + 1) / warmup)
        loss, mse, acts = sae_loss(sae, x, l1_coeff)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        sae.project_decoder_grad()
        opt.step()
        sae.normalize_decoder()
        if x.device.type == "mps":
            # MPS queues work asynchronously and frees nothing until it has run; without a sync the
            # queued steps alone overran a 2 GB cap.
            torch.mps.synchronize()

        with torch.no_grad():
            fired = (acts > 0).any(dim=0)
            tokens_since_fired += len(x)
            tokens_since_fired[fired] = 0
        if on_step is not None:
            on_step(step, sae)
        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            log.step.append(step)
            log.mse.append(mse.item())
            log.l0_mean.append((acts > 0).float().sum(dim=-1).mean().item())
            log.live_frac.append((tokens_since_fired < cfg.dead_window_tokens).float().mean().item())
    return log


@torch.no_grad()
def live_mask(sae: SAE, x: Tensor, chunk: int = 8192) -> Tensor:
    fired = torch.zeros(sae.dict_size, dtype=torch.bool, device=sae.W_dec.device)
    for i in range(0, len(x), chunk):
        fired |= (sae.encode(x[i : i + chunk]) > 0).any(dim=0)
    return fired
