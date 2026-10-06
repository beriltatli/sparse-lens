from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

Patch = Callable[[Tensor], Tensor]


def load_model(model_cfg: dict[str, Any], device: str = "cpu") -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    dtype = getattr(torch, model_cfg["dtype"])
    tok = AutoTokenizer.from_pretrained(model_cfg["name"], revision=model_cfg["revision"])
    model = AutoModelForCausalLM.from_pretrained(model_cfg["name"], revision=model_cfg["revision"], dtype=dtype)
    model.eval().requires_grad_(False)
    return model.to(device), tok


def resid_site(model: PreTrainedModel, layer: int) -> nn.Module:
    # GPT-NeoX blocks add attention and MLP outputs into the residual in parallel; the block's
    # first output is the residual stream after both. Other architectures need their own path.
    return model.gpt_neox.layers[layer]


@contextmanager
def patched(model: PreTrainedModel, layer: int, patch: Patch) -> Iterator[None]:
    def hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
        if isinstance(out, tuple):
            return (patch(out[0]), *out[1:])
        return patch(out)

    handle = resid_site(model, layer).register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def capture(model: PreTrainedModel, tokens: Tensor, layer: int) -> Tensor:
    store: list[Tensor] = []

    def grab(acts: Tensor) -> Tensor:
        store.append(acts.detach().clone())
        return acts

    with patched(model, layer, grab):
        model(tokens)
    return store[0]


@torch.no_grad()
def logits(model: PreTrainedModel, tokens: Tensor, layer: int | None = None, patch: Patch | None = None) -> Tensor:
    if patch is None:
        return model(tokens).logits
    with patched(model, layer, patch):
        return model(tokens).logits


@torch.no_grad()
def identity_patch_error(model: PreTrainedModel, tokens: Tensor, layer: int) -> float:
    # The injected tensor comes from a separate forward pass, not the hook's own input, so this
    # fails if the hook site, dtype handling or a stateful module makes runs differ.
    clean = logits(model, tokens)
    acts = capture(model, tokens, layer)
    patched_logits = logits(model, tokens, layer, lambda _a: acts)
    return (patched_logits - clean).abs().max().item()
