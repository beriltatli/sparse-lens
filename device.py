import torch

MPS_MEMORY_FRACTION = 0.4


def pick_device() -> str:
    # Measured on the M3 laptop: GPT-2 small, 200x10 tokens, 518 ms/forward on CPU vs 231 ms on MPS,
    # with the identity patch exact (0.0) on both. Results record the device they ran on.
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        # The MPS allocator keeps freed buffers; scripts.baselines grew to 5.7 GB on the 8 GB laptop
        # and was killed once. Past this cap it releases its cache before allocating more.
        torch.mps.set_per_process_memory_fraction(MPS_MEMORY_FRACTION)
        return "mps"
    return "cpu"
