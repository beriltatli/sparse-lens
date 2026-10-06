import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def lm(cfg):
    from patch.harness import load_model

    torch.manual_seed(cfg["seed"])
    return load_model(cfg["model"])


@pytest.fixture(scope="session")
def tokens(cfg, lm):
    _, tok = lm
    text = (
        "The court cited Smith v. Jones, 512 U.S. 218 (1994), in its opinion. "
        "def f(x):\n    return x ** 2 + 1\n"
        "ATGCGTACGTTAGC is a short DNA fragment. Paris is the capital of France, and the "
        "third item in the list is apples. "
    ) * 8
    ids = tok(text, return_tensors="pt").input_ids[:, : cfg["patch"]["seq_len"]]
    return torch.cat([ids, ids.roll(7, dims=1)])
