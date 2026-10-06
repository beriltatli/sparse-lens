from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from behave.metric import logit_diff
from data.templates import FAMILIES, MinimalPair
from patch.harness import last_logits


def verb_ids(tok: PreTrainedTokenizerBase, verb_pair: Sequence[str]) -> tuple[int, int]:
    sg, pl = (tok.encode(" " + v) for v in verb_pair)
    if len(sg) != 1 or len(pl) != 1:
        raise ValueError(f"verb pair {verb_pair} is not single-token with a leading space")
    return sg[0], pl[0]


def family_tokens(pairs: Sequence[MinimalPair], family: str) -> tuple[list[MinimalPair], Tensor, Tensor]:
    fam = [p for p in pairs if p.family == family]
    sg = torch.tensor([p.singular.ids for p in fam])
    pl = torch.tensor([p.plural.ids for p in fam])
    return fam, sg, pl


@dataclass
class SentenceScore:
    pair_id: int
    condition: str
    plural: bool
    split: str
    subject: str
    logit_diff: dict[str, float]   # verb pair name -> correct minus incorrect


@torch.no_grad()
def score_sentences(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    pairs: Sequence[MinimalPair],
    verb_pairs: Sequence[Sequence[str]],
    batch_size: int,
    device: str,
) -> list[SentenceScore]:
    ids = {"/".join(vp): verb_ids(tok, vp) for vp in verb_pairs}
    scores: list[SentenceScore] = []
    for family in FAMILIES:
        fam, sg, pl = family_tokens(pairs, family)
        for plural, toks in ((False, sg), (True, pl)):
            for i in range(0, len(fam), batch_size):
                last = last_logits(model, toks[i : i + batch_size].to(device)).float().cpu()
                n = len(last)
                lds = {}
                for name, (s_id, p_id) in ids.items():
                    correct = torch.full((n,), p_id if plural else s_id)
                    incorrect = torch.full((n,), s_id if plural else p_id)
                    lds[name] = logit_diff(last, correct, incorrect)
                for j, p in enumerate(fam[i : i + n]):
                    sent = p.plural if plural else p.singular
                    scores.append(SentenceScore(p.pair_id, sent.condition, plural, p.split, p.subject,
                                                {k: v[j].item() for k, v in lds.items()}))
    return scores
