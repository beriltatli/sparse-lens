from collections.abc import Iterator

import torch
from torch import Tensor, nn
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from patch.harness import patched


def truncate_to_site(model: PreTrainedModel, site: int) -> PreTrainedModel:
    # resid_pre[site] does not depend on blocks site.., so collection drops them. In place: callers
    # must not reuse this model for logits.
    model.transformer.h = nn.ModuleList(model.transformer.h[:site])
    return model


def token_windows(
    tok: PreTrainedTokenizerBase, parquet_path: str, seq_len: int, batch_seqs: int
) -> Iterator[Tensor]:
    # Same window format as evaluate.general_loss.text_tokens: <|endoftext|> first, documents
    # separated by <|endoftext|>. Reads one row batch at a time, so the corpus never sits in memory.
    import pyarrow.parquet as pq

    need = batch_seqs * (seq_len - 1)
    ids: list[int] = []
    for rows in pq.ParquetFile(parquet_path).iter_batches(batch_size=2000, columns=["text"]):
        texts = [t for t in rows.column("text").to_pylist() if t.strip()]
        for enc in tok(texts)["input_ids"] if texts else []:
            ids.extend(enc)
            ids.append(tok.eos_token_id)
        while len(ids) >= need:
            body = torch.tensor(ids[:need]).view(batch_seqs, seq_len - 1)
            ids = ids[need:]
            yield torch.cat([torch.full((batch_seqs, 1), tok.eos_token_id), body], dim=1)


@torch.no_grad()
def site_acts(model: PreTrainedModel, tokens: Tensor, site: int) -> Tensor:
    # Position 0 is GPT-2's attention sink, with a norm hundreds of times the others; an SAE that
    # sees it spends its squared error there. Dropped here and never edited by any intervention.
    store: list[Tensor] = []

    def grab(acts: Tensor) -> Tensor:
        store.append(acts.detach())
        return acts

    with patched(model, site, grab):
        model.transformer(tokens)  # not model(...): the unembedding is most of the memory
    if tokens.device.type == "mps":
        torch.mps.synchronize()  # release this forward's intermediates before the next is queued
    a = store[0]
    return a[:, 1:].reshape(-1, a.shape[-1]).float()


def shuffled_batches(
    model: PreTrainedModel, windows: Iterator[Tensor], site: int, batch_size: int, buffer_tokens: int,
    device: str, seed: int,
) -> Iterator[Tensor]:
    # Neighbouring tokens are strongly correlated, so batches are drawn from a shuffled buffer; half
    # is refilled whenever half has been used. fp16 on CPU: 2^17 tokens x 768 is 200 MB.
    gen = torch.Generator().manual_seed(seed)
    buf: Tensor | None = None
    while True:
        parts = [] if buf is None else [buf]
        have = 0 if buf is None else len(buf)
        while have < buffer_tokens:
            tokens = next(windows, None)
            if tokens is None:
                return  # corpus exhausted: end the stream, never loop it silently
            parts.append(site_acts(model, tokens.to(device), site).half().cpu())
            have += len(parts[-1])
        buf = torch.cat(parts)
        del parts
        buf = buf[torch.randperm(len(buf), generator=gen)]
        n_batches = max(1, len(buf) // 2 // batch_size)
        for i in range(n_batches):
            yield buf[i * batch_size : (i + 1) * batch_size].to(device).float()
        buf = buf[n_batches * batch_size :].clone()
