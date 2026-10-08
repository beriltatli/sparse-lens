import torch


def pick_device() -> str:
    # Measured on the M3 laptop: GPT-2 small, 200x10 tokens, 518 ms/forward on CPU vs 231 ms on MPS,
    # with the identity patch exact (0.0) on both. Results record the device they ran on.
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
