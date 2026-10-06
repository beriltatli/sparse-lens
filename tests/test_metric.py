import torch

from behave.metric import logit_diff, summarize


def test_logit_diff_on_hand_built_logits():
    logits = torch.tensor([[0.0, 2.0, -1.0], [5.0, 1.0, 1.0]])
    ld = logit_diff(logits, correct=torch.tensor([1, 2]), incorrect=torch.tensor([2, 0]))
    assert torch.equal(ld, torch.tensor([3.0, -4.0]))


def test_summarize_accuracy_is_the_sign():
    s = summarize(torch.tensor([1.0, 2.0, -0.5, 3.0]))
    assert s["accuracy"] == 0.75
    assert s["logit_diff_mean"] == 1.375
    lo, hi = s["accuracy_ci95"]
    assert 0.0 <= lo <= 0.75 <= hi <= 1.0
