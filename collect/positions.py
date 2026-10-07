from collections.abc import Sequence

import torch
from torch import Tensor
from transformers import PreTrainedModel

from behave.agreement import family_tokens
from causal.direction_effects import position_index
from data.templates import FAMILIES, MinimalPair
from patch.harness import capture

POSITIONS: tuple[str, ...] = ("subject", "final")


@torch.no_grad()
def sentence_acts(
    model: PreTrainedModel, pairs: Sequence[MinimalPair], sites: Sequence[int], batch_size: int, device: str
) -> tuple[Tensor, Tensor, list[str], list[int]]:
    # Returns acts (n_sentences, n_sites, len(POSITIONS), d_model) on CPU, subject plurality,
    # condition and pair_id per sentence. Kept per batch on the GPU and moved off immediately:
    # all 13 sites for 200 ten-token sentences is ~80 MB, the whole split would not need to be.
    acts, plural, conds, pair_ids = [], [], [], []
    for family in FAMILIES:
        fam, sg, pl = family_tokens(pairs, family)
        if not fam:
            continue
        idx = [position_index(sg.shape[1], p) for p in POSITIONS]
        for is_pl, toks in ((False, sg), (True, pl)):
            for i in range(0, len(fam), batch_size):
                got = capture(model, toks[i : i + batch_size].to(device), sites)
                acts.append(torch.stack([got[s][:, idx] for s in sites], dim=1).float().cpu())
                batch = fam[i : i + batch_size]
                plural.extend([is_pl] * len(batch))
                conds.extend((p.plural if is_pl else p.singular).condition for p in batch)
                pair_ids.extend(p.pair_id for p in batch)
    return torch.cat(acts), torch.tensor(plural), conds, pair_ids
