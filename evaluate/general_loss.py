from collections.abc import Sequence

import torch
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from patch.harness import Patch, patched


def text_tokens(tok: PreTrainedTokenizerBase, texts: Sequence[str], n_seq: int, seq_len: int) -> Tensor:
    # Concatenate non-empty lines with <|endoftext|> separators and cut into fixed windows; each
    # window starts with <|endoftext|> so position 0 is never an arbitrary mid-sentence token.
    ids: list[int] = []
    for t in texts:
        if t.strip():
            ids.extend(tok.encode(t))
            ids.append(tok.eos_token_id)
        if len(ids) >= n_seq * (seq_len - 1):
            break
    body = torch.tensor(ids[: n_seq * (seq_len - 1)]).view(n_seq, seq_len - 1)
    return torch.cat([torch.full((n_seq, 1), tok.eos_token_id), body], dim=1)


@torch.no_grad()
def mean_ce(
    model: PreTrainedModel, tokens: Tensor, batch_size: int, device: str,
    site: int | None = None, patch: Patch | None = None,
) -> float:
    # Mean next-token cross-entropy in nats over every predicted position.
    total, count = 0.0, 0
    for i in range(0, len(tokens), batch_size):
        x = tokens[i : i + batch_size].to(device)
        if patch is None:
            logits = model(x).logits
        else:
            with patched(model, site, patch):
                logits = model(x).logits
        ce = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1).float(), x[:, 1:].flatten(), reduction="sum")
        total += ce.item()
        count += x[:, 1:].numel()
    return total / count


def load_general_text(gcfg: dict) -> list[str]:
    # Imported here so the laptop, which never runs this, does not need pyarrow installed.
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(gcfg["dataset"], gcfg["file"], repo_type="dataset", revision=gcfg["revision"])
    return pq.read_table(path).column("text").to_pylist()
