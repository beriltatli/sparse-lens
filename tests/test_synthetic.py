import torch

from sae.model import SAE
from sae.train import TrainConfig, live_mask, train_sae
from synthetic.recovery import max_cos, score_recovery
from synthetic.superposition import SuperpositionGenerator


def test_max_cos_on_known_cases():
    eye = torch.eye(3)
    assert torch.allclose(max_cos(eye, eye), torch.ones(3))
    assert torch.allclose(max_cos(eye, -eye), torch.zeros(3))  # sign matters for non-negative latents
    rot = torch.tensor([[1.0, 1.0, 0.0]])
    assert torch.allclose(max_cos(eye[:1], rot), torch.tensor([2**-0.5]))


def test_score_recovery_counts():
    true = torch.eye(4)
    dec = torch.cat([torch.eye(4)[:3] * 5, torch.tensor([[0.0, 0.0, 1.0, 1.0]])])
    rec = score_recovery(true, dec, torch.tensor([True, True, True, True]), match_threshold=0.9)
    assert rec.n_found == 3 and rec.n_unmatched_live == 1
    assert abs(rec.mmcs - (3 + 2**-0.5) / 4) < 1e-6


def test_generator_sparsity_matches_spec():
    gen = SuperpositionGenerator(16, 64, 0.01, 0.05, 0.0, seed=0)
    b = gen.sample(200_000)
    assert abs((b.coeffs > 0).sum(1).float().mean().item() - gen.expected_l0) < 0.02
    assert torch.allclose(b.acts, b.coeffs @ gen.directions, atol=1e-5)


def test_topk_sae_recovers_ground_truth(cfg):
    # The pre-registered check at the configured scale: top-k only. The L1 variant's result is
    # reported by scripts/synthetic_recovery.py, pass or fail, and is not asserted here.
    s = cfg["synthetic"]
    torch.manual_seed(cfg["seed"])
    gen = SuperpositionGenerator(s["d"], s["n_true"], s["p_min"], s["p_max"], s["noise_std"], cfg["seed"])
    sae = SAE(s["d"], s["dict_size"], "topk", k=s["topk_k"], seed=cfg["seed"])
    train_sae(sae, iter(lambda: gen.sample(s["batch_size"]).acts, None),
              TrainConfig(steps=s["steps"], lr=s["lr"], log_every=10**9))
    live = live_mask(sae, gen.sample(s["eval_samples"]).acts)
    rec = score_recovery(gen.directions, sae.W_dec.detach(), live, s["match_threshold"])
    assert rec.mmcs > s["mmcs_threshold"]
    assert rec.n_found == s["n_true"]
