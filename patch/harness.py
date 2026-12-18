from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from typing import Any

import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

Patch = Callable[[Tensor], Tensor]


def load_model(model_cfg: dict[str, Any], device: str = "cpu") -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    dtype = getattr(torch, model_cfg["dtype"])
    tok = AutoTokenizer.from_pretrained(model_cfg["name"], revision=model_cfg["revision"])
    model = AutoModelForCausalLM.from_pretrained(model_cfg["name"], revision=model_cfg["revision"], dtype=dtype)
    model.eval().requires_grad_(False)
    return model.to(device), tok


def n_sites(model: PreTrainedModel) -> int:
    return len(model.transformer.h) + 1


@contextmanager
def patched(model: PreTrainedModel, site: int, patch: Patch) -> Iterator[None]:
    # Site l is resid_pre of block l: the residual stream entering it. l == n_layers is the last
    # block's output before ln_f. HF's own hidden_states[n_layers] is after ln_f, so it is not
    # the same tensor and must not be used as the reference for the final site.
    blocks = model.transformer.h
    if site == 0:
        def pre_hook(_mod: Any, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
            return (patch(args[0]), *args[1:]), kwargs

        handle = blocks[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
    else:
        def hook(_mod: Any, _inp: Any, out: Any) -> Any:
            if isinstance(out, tuple):
                return (patch(out[0]), *out[1:])
            return patch(out)

        handle = blocks[site - 1].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def capture(model: PreTrainedModel, tokens: Tensor, sites: Sequence[int]) -> dict[int, Tensor]:
    store: dict[int, Tensor] = {}
    hooks = []
    for s in sites:
        def grab(acts: Tensor, s: int = s) -> Tensor:
            store[s] = acts.detach().clone()
            return acts

        hooks.append(patched(model, s, grab))
    for h in hooks:
        h.__enter__()
    try:
        model.transformer(tokens)  # not model(...): no site needs the unembedding, the largest tensor
    finally:
        for h in reversed(hooks):
            h.__exit__(None, None, None)
    return store


@torch.no_grad()
def logits(model: PreTrainedModel, tokens: Tensor, site: int | None = None, patch: Patch | None = None) -> Tensor:
    if patch is None:
        return model(tokens).logits
    with patched(model, site, patch):
        return model(tokens).logits


@torch.no_grad()
def last_logits(
    model: PreTrainedModel, tokens: Tensor, site: int | None = None, patch: Patch | None = None
) -> Tensor:
    # Unembeds only the final position: full logits are batch x seq x 50257 floats (~400 MB for
    # 200 ten-token sentences), and every behavioural metric here reads the last position only.
    with patched(model, site, patch) if patch is not None else nullcontext():
        hidden = model.transformer(tokens).last_hidden_state[:, -1]
    return model.lm_head(hidden)


def patch_from(source: Tensor, positions: Sequence[int] | slice) -> Patch:
    # Replace only the given token positions with the source run's activations. Source and target
    # must be token-aligned (same template), which minimal pairs guarantee.
    def apply(acts: Tensor) -> Tensor:
        out = acts.clone()
        out[:, positions] = source[:, positions]
        return out

    return apply


@torch.no_grad()
def identity_patch_error(model: PreTrainedModel, tokens: Tensor, site: int) -> float:
    # The injected tensor comes from a separate forward pass, not the hook's own input, so this
    # fails if the hook site, dtype handling or a stateful module makes runs differ.
    clean = logits(model, tokens)
    acts = capture(model, tokens, [site])[site]
    return (logits(model, tokens, site, lambda _a: acts) - clean).abs().max().item()
