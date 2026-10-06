import pytest

from behave.agreement import family_tokens
from patch.harness import identity_patch_error, n_sites

pytestmark = pytest.mark.model


def test_identity_patch_reproduces_gpt2_logits(cfg, lm, pairs):
    _, sg, _ = family_tokens(pairs, "pp2")
    for site in range(n_sites(lm)):
        assert identity_patch_error(lm, sg[:32], site) <= cfg["patch"]["identity_tol"]
