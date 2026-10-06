import numpy as np
import pytest
import torch

from sae.model import SAE, sae_loss, topk_relu
from sae.train import TrainConfig, train_sae


@pytest.mark.parametrize("kind", ["l1", "topk"])
def test_gradients_match_finite_differences(kind):
    torch.manual_seed(0)
    sae = SAE(6, 10, kind, k=3).double()
    with torch.no_grad():
        sae.b_enc.normal_(0, 0.1)
    x = torch.randn(5, 6, dtype=torch.float64)
    params = [sae.W_enc, sae.b_enc, sae.W_dec, sae.b_dec]

    def f(w_enc, b_enc, w_dec, b_dec):
        for p, v in zip(params, (w_enc, b_enc, w_dec, b_dec)):
            p.data = v
        return sae_loss(sae, x, l1_coeff=0.3)[0]

    # Away from ReLU kinks and top-k ties the loss is smooth, so central differences at eps=1e-6
    # must agree with autograd; seed 0 places no pre-activation within eps of a boundary.
    def g(*vals):
        w_enc, b_enc, w_dec, b_dec = vals
        pre = (x - b_dec) @ w_enc + b_enc
        acts = topk_relu(pre, 3) if kind == "topk" else pre.relu()
        recon = acts @ w_dec + b_dec
        loss = (recon - x).pow(2).sum(-1).mean()
        return loss + 0.3 * acts.abs().sum(-1).mean() if kind == "l1" else loss

    inputs = tuple(p.detach().clone().requires_grad_(True) for p in params)
    assert torch.autograd.gradcheck(g, inputs, eps=1e-6, atol=1e-5)
    # and the module's own loss is the same function
    assert torch.allclose(f(*[i.detach() for i in inputs]), g(*inputs))


def test_topk_is_exact():
    rng = np.random.default_rng(0)
    pre = rng.standard_normal((200, 64))
    k = 7
    out = topk_relu(torch.from_numpy(pre), k).numpy()
    ref = np.zeros_like(pre)
    idx = np.argsort(-pre, axis=1)[:, :k]
    np.put_along_axis(ref, idx, np.maximum(np.take_along_axis(pre, idx, 1), 0), 1)
    assert np.array_equal(out, ref)
    assert ((out != 0).sum(1) <= k).all()


def test_topk_keeps_fewer_than_k_when_few_are_positive():
    pre = torch.tensor([[3.0, -1.0, -2.0, 0.5, -0.1]])
    assert torch.equal(topk_relu(pre, 3), torch.tensor([[3.0, 0.0, 0.0, 0.5, 0.0]]))


@pytest.mark.parametrize("kind", ["l1", "topk"])
def test_decoder_norm_holds_after_every_step(kind):
    torch.manual_seed(0)
    sae = SAE(16, 48, kind, k=4)
    norms_ok = []

    def check(_step, s):
        norms_ok.append(torch.allclose(s.W_dec.norm(dim=1), torch.ones(48), atol=1e-6))

    batches = iter(lambda: torch.randn(256, 16) * 3, None)
    train_sae(sae, batches, TrainConfig(steps=50, lr=1e-2, l1_coeff=0.1), on_step=check)
    assert len(norms_ok) == 50 and all(norms_ok)


def test_projected_grad_is_orthogonal_to_decoder_rows():
    torch.manual_seed(0)
    sae = SAE(8, 20, "l1")
    sae_loss(sae, torch.randn(32, 8), 0.1)[0].backward()
    sae.project_decoder_grad()
    assert (sae.W_dec.grad * sae.W_dec).sum(1).abs().max() < 1e-6
