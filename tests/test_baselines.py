import torch

from baselines.diff_of_means import diff_of_means
from baselines.linear_probe import fit_probe, probe_accuracy
from baselines.random_dirs import random_directions
from behave.agreement import family_tokens
from causal.direction_effects import Direction, direction_effects, family_effects
from data.templates import SUBJECT_POS
from evaluate.general_loss import mean_ce
from patch.directional import projection_from, set_projection, unit
from patch.harness import capture


def _separable(n=400, d=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    u = unit(torch.randn(d, generator=g))
    plural = torch.arange(n) % 2 == 0
    acts = torch.randn(n, d, generator=g) + 3.0 * torch.where(plural, 1.0, -1.0)[:, None] * u
    return acts, plural, u


def test_diff_of_means_recovers_the_separating_direction():
    acts, plural, u = _separable()
    assert torch.dot(unit(diff_of_means(acts, plural)), u) > 0.98


def test_probe_separates_and_reads_the_right_direction():
    acts, plural, u = _separable()
    probe = fit_probe(acts, plural, l2=1e-3, steps=100)
    assert probe_accuracy(probe, acts, plural) == 1.0
    assert torch.dot(probe.direction(), u) > 0.95


def test_set_projection_changes_only_the_component_along_u():
    g = torch.Generator().manual_seed(1)
    acts = torch.randn(3, 5, 8, generator=g)
    u = unit(torch.randn(8, generator=g))
    out = set_projection(u, 2.5, [1, 3])(acts)
    assert torch.allclose(out[:, [1, 3]] @ u, torch.full((3, 2), 2.5), atol=1e-5)
    resid = lambda x: x - (x @ u)[..., None] * u
    assert torch.allclose(resid(out), resid(acts), atol=1e-5)
    assert torch.equal(out[:, [0, 2, 4]], acts[:, [0, 2, 4]])


def test_projection_from_self_is_identity():
    acts = torch.randn(2, 4, 8)
    u = unit(torch.randn(8))
    assert torch.allclose(projection_from(u, acts, [2])(acts), acts, atol=1e-6)


def test_random_directions_are_unit_and_seeded():
    r = random_directions(5, 16, seed=3)
    assert torch.allclose(r.norm(dim=1), torch.ones(5))
    assert torch.equal(r, random_directions(5, 16, seed=3))


def test_patching_along_the_embedding_difference_turns_target_into_partner(tiny_lm, pairs):
    # At site 0 the subject position holds wte[noun] + wpe[3]; the pair differs only by
    # wte[pl] - wte[sg]. Patching the projection onto that difference therefore makes the target
    # activation exactly the partner's, so the target-oriented patched logit diff must equal the
    # negative of the partner's own clean logit diff.
    fam, sg, pl = family_tokens([p for p in pairs if p.family == "simple"][:1], "simple")
    wte = tiny_lm.transformer.wte.weight
    u = unit(wte[pl[0, SUBJECT_POS]] - wte[sg[0, SUBJECT_POS]])
    d = Direction("emb", u, 0.0)
    fwd = family_effects(tiny_lm, sg, pl, False, 0, SUBJECT_POS, [d], 318, 389)
    rev = family_effects(tiny_lm, pl, sg, True, 0, SUBJECT_POS, [d], 318, 389)
    assert torch.allclose(fwd["emb:patch"], -rev["clean"], atol=1e-4)
    assert torch.allclose(rev["emb:patch"], -fwd["clean"], atol=1e-4)


def test_direction_effects_tables_every_condition(tiny_lm, pairs):
    sub = [p for p in pairs if p.pair_id % 50 == 0]
    d = Direction("r", random_directions(1, 16, 0)[0], 0.0)
    table = direction_effects(tiny_lm, sub, 1, "final", [d], 318, 389, batch_size=8, device="cpu")
    for c, rows in table.items():
        assert 0.0 <= rows["r"]["flip_rate"] <= 1.0 and rows["r"]["n"] > 0


def test_mean_ce_matches_hf_loss(tiny_lm, pairs):
    _, sg, _ = family_tokens(pairs, "pp2")
    x = sg[:6]
    ref = tiny_lm(x, labels=x).loss.item()
    assert abs(mean_ce(tiny_lm, x, batch_size=4, device="cpu") - ref) < 1e-5
