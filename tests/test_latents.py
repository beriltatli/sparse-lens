import torch

from causal.direction_effects import direction_effects
from causal.latent_effects import FullResidual, LatentSet, ScaledSAE
from collect.stream import shuffled_batches, site_acts, truncate_to_site
from patch.harness import capture
from sae.model import SAE
from selection.rank import dom_attribution, random_active_sets


def _sae(d=16, m=40, k=6, scale=0.5):
    return ScaledSAE(SAE(d, m, "topk", k=k, seed=0), scale)


def test_latent_patch_from_self_is_identity():
    s, x = _sae(), torch.randn(3, 5, 16)
    ls = LatentSet("a", s, torch.arange(40), torch.zeros(40))
    assert torch.allclose(ls.patch_from(x, [2])(x), x, atol=1e-5)


def test_latent_patch_moves_by_the_decoder_rows_and_only_at_the_position():
    s, x, src = _sae(), torch.randn(3, 5, 16), torch.randn(3, 5, 16)
    idx = torch.tensor([1, 7, 30])
    out = LatentSet("a", s, idx, torch.zeros(3)).patch_from(src, [2])(x)
    want = x[:, 2] + (s.encode(src[:, 2]) - s.encode(x[:, 2]))[:, idx] @ s.sae.W_dec[idx] / s.scale
    assert torch.allclose(out[:, 2], want, atol=1e-5)
    keep = [0, 1, 3, 4]
    assert torch.equal(out[:, keep], x[:, keep])


def test_patching_all_latents_leaves_only_the_error_difference():
    s, x, src = _sae(), torch.randn(4, 1, 16), torch.randn(4, 1, 16)
    out = LatentSet("all", s, torch.arange(40), torch.zeros(40)).patch_from(src, [0])(x)
    assert torch.allclose(out - s.reconstruct(src), x - s.reconstruct(x), atol=1e-5)


def test_dom_attribution_sums_to_the_reconstructed_share():
    s, x = _sae(), torch.randn(200, 16)
    plural = torch.arange(200) % 2 == 0
    x[plural] += 2.0
    dom = x[plural].mean(0) - x[~plural].mean(0)
    rec = s.reconstruct(x)
    rec_dom = rec[plural].mean(0) - rec[~plural].mean(0)
    total = dom_attribution(s.encode(x), plural, s.sae.W_dec, dom, s.scale).sum()
    assert torch.allclose(total, rec_dom @ dom / (dom @ dom), atol=1e-4)


def test_random_sets_avoid_the_excluded_and_the_silent():
    lat = torch.rand(50, 20)
    lat[:, 10:] = 0
    for r in random_active_sets(lat, torch.tensor([0, 1]), 4, 5, seed=0):
        assert len(set(r.tolist())) == 4 and set(r.tolist()) <= set(range(2, 10))


def test_full_residual_patch_at_site_zero_is_the_partner(tiny_lm, pairs):
    sub = [p for p in pairs if p.family == "pp"][:6]
    t = direction_effects(tiny_lm, sub, 0, "subject", [FullResidual("full", torch.zeros(16))], 318, 389, 4, "cpu")
    # patched logit diff, target-oriented, pooled over a pair = minus the partner's clean one
    n = {c: t[c]["full"]["n"] for c in t}
    patched = sum(t[c]["full"]["patched_ld"] * n[c] for c in t)
    clean = sum(t[c]["full"]["clean_ld"] * n[c] for c in t)
    assert abs(patched + clean) < 1e-3


def test_truncated_model_gives_the_same_activations():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    lm = GPT2LMHeadModel(GPT2Config(n_layer=3, n_embd=16, n_head=2, n_positions=32)).eval().requires_grad_(False)
    toks = torch.randint(0, 1000, (4, 9))
    want = capture(lm, toks, [2])[2][:, 1:].reshape(-1, 16)
    assert torch.equal(site_acts(truncate_to_site(lm, 2), toks, 2), want)
    # the stream ends with the corpus and yields full batches
    stream = shuffled_batches(lm, iter([toks] * 10), 2, 16, 64, "cpu", 0)
    sizes = [len(b) for b in stream]
    assert sizes and set(sizes) == {16}
