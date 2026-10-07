from torch import Tensor


def diff_of_means(acts: Tensor, plural: Tensor) -> Tensor:
    # mean(plural-subject activations) - mean(singular-subject activations). Unnormalized: the norm
    # is the size of the class separation in residual units, reported alongside the unit direction.
    return acts[plural].mean(0) - acts[~plural].mean(0)
