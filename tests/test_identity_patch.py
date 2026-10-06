import pytest
import torch

from patch.harness import capture, identity_patch_error, logits

pytestmark = pytest.mark.model


def test_identity_patch_reproduces_logits(cfg, lm, tokens):
    model, _ = lm
    err = identity_patch_error(model, tokens, cfg["model"]["layer"])
    assert err <= cfg["patch"]["identity_tol"]


def test_hook_site_is_the_residual_stream(cfg, lm, tokens):
    model, _ = lm
    layer = cfg["model"]["layer"]
    hidden = model(tokens, output_hidden_states=True).hidden_states
    # hidden_states[0] is the embedding, so block `layer` writes hidden_states[layer + 1]
    # (true for every block except the last, where HF applies the final LayerNorm first).
    assert torch.equal(capture(model, tokens, layer), hidden[layer + 1])


def test_non_identity_patch_changes_logits(cfg, lm, tokens):
    model, _ = lm
    layer = cfg["model"]["layer"]
    diff = (logits(model, tokens, layer, torch.zeros_like) - logits(model, tokens)).abs().max().item()
    assert diff > 1.0
