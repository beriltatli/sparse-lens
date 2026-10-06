import torch

from behave.agreement import family_tokens
from behave.layer_sweep import interchange_sweep
from data.templates import SUBJECT_POS
from patch.harness import capture, identity_patch_error, last_logits, logits, n_sites, patch_from


def test_identity_patch_at_every_site(tiny_lm, pairs):
    _, sg, _ = family_tokens(pairs, "pp2")
    for site in range(n_sites(tiny_lm)):
        assert identity_patch_error(tiny_lm, sg[:20], site) <= 1e-6


def test_sites_match_hf_hidden_states(tiny_lm, pairs):
    _, sg, _ = family_tokens(pairs, "pp")
    hidden = tiny_lm(sg[:8], output_hidden_states=True).hidden_states
    acts = capture(tiny_lm, sg[:8], range(n_sites(tiny_lm)))
    # HF's last entry is after ln_f; ours is before it, so only sites below n_layers compare.
    for site in range(n_sites(tiny_lm) - 1):
        assert torch.equal(acts[site], hidden[site])


def test_last_logits_equals_full_logits_last_position(tiny_lm, pairs):
    _, sg, _ = family_tokens(pairs, "rc")
    assert torch.allclose(last_logits(tiny_lm, sg[:8]), logits(tiny_lm, sg[:8])[:, -1], atol=1e-6)


def test_patching_before_the_subject_changes_nothing(tiny_lm, pairs):
    # Tokens before SUBJECT_POS are identical within a pair and attention is causal, so the
    # partner's activations there are the same numbers.
    _, sg, pl = family_tokens(pairs, "simple")
    src = capture(tiny_lm, pl[:16], range(n_sites(tiny_lm)))
    clean = last_logits(tiny_lm, sg[:16])
    for site, acts in src.items():
        assert torch.equal(last_logits(tiny_lm, sg[:16], site, patch_from(acts, list(range(SUBJECT_POS)))), clean)


def test_sweep_normalization_is_exactly_one_for_a_token_swap(tiny_lm, pairs):
    # At site 0 the residual is token + position embedding, so patching the subject position is
    # the same as swapping the input token: the target becomes its partner, effect exactly 1,
    # in both patching directions pooled. Catches sign and normalization bugs.
    small = [p for p in pairs if p.family == "pp"][:12]
    out = interchange_sweep(tiny_lm, small, sg_id=318, pl_id=389, batch_size=5, device="cpu")
    for cond in ("pp_matched", "pp_attractor"):
        eff = torch.tensor(out[cond]["normalized_effect"])
        assert abs(eff[0, SUBJECT_POS].item() - 1.0) < 1e-4
        assert eff[:, :SUBJECT_POS].abs().max().item() < 1e-6
