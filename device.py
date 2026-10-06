import torch


def pick_device() -> str:
    # MPS is skipped on purpose: several ops used later (topk backward, scatter on large dicts)
    # have been slower or non-deterministic there, and the laptop is not the training machine.
    return "cuda" if torch.cuda.is_available() else "cpu"
