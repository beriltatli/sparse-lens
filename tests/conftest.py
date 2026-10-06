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
def tok(cfg):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])


@pytest.fixture(scope="session")
def pairs(cfg, tok):
    from data.templates import generate_pairs

    return generate_pairs(tok, cfg["data"]["pairs_per_family"], cfg["data"]["select_frac"], cfg["seed"])[0]


@pytest.fixture(scope="session")
def tiny_lm():
    # Same module structure and hook sites as GPT-2 small, random weights, a few MB. Harness
    # mechanics are tested here so they run on the 8 GB laptop without the 548 MB checkpoint.
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=16, n_head=2, n_positions=32))
    return model.eval().requires_grad_(False)


@pytest.fixture(scope="session")
def lm(cfg):
    from patch.harness import load_model

    return load_model(cfg["model"])[0]
