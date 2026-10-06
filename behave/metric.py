import torch
from torch import Tensor


def logit_diff(last_logits: Tensor, correct: Tensor, incorrect: Tensor) -> Tensor:
    # Units: raw logits (nats of log-odds between the two verb forms). Positive = model prefers
    # the grammatical form; the sign is accuracy, the magnitude is confidence.
    return (last_logits.gather(1, correct[:, None]) - last_logits.gather(1, incorrect[:, None])).squeeze(1)


def bootstrap_ci(x: Tensor, n_boot: int = 2000, seed: int = 0, q: float = 0.95) -> tuple[float, float]:
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(x), (n_boot, len(x)), generator=gen)
    means = x[idx].mean(dim=1)
    lo, hi = means.quantile(torch.tensor([(1 - q) / 2, (1 + q) / 2])).tolist()
    return lo, hi


def summarize(ld: Tensor) -> dict[str, float]:
    acc = (ld > 0).float()
    acc_lo, acc_hi = bootstrap_ci(acc)
    mean_lo, mean_hi = bootstrap_ci(ld)
    return {
        "n": len(ld),
        "accuracy": acc.mean().item(), "accuracy_ci95": [acc_lo, acc_hi],
        "logit_diff_mean": ld.mean().item(), "logit_diff_ci95": [mean_lo, mean_hi],
        "logit_diff_median": ld.median().item(),
    }
