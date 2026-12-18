from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor
from transformers import PreTrainedModel

from behave.agreement import family_tokens
from data.templates import FAMILIES, SUBJECT_POS, MinimalPair
from patch.directional import projection_from, set_projection
from patch.harness import Patch, capture, last_logits


@dataclass
class Direction:
    name: str
    u: Tensor          # unit vector, activation space
    mu: float          # select-split mean of x.u at this site and position: the ablation value

    def ablate(self, positions: Sequence[int] | slice) -> Patch:
        return set_projection(self.u, self.mu, positions)

    def patch_from(self, src_acts: Tensor, positions: Sequence[int] | slice) -> Patch:
        return projection_from(self.u, src_acts, positions)


class Intervention(Protocol):
    # What the effect table needs: a necessity edit (ablate to a typical value) and a sufficiency
    # edit (take the partner's value). Directions and SAE latent sets go through the same loop.
    name: str

    def ablate(self, positions: Sequence[int] | slice) -> Patch: ...

    def patch_from(self, src_acts: Tensor, positions: Sequence[int] | slice) -> Patch: ...


def position_index(family_length: int, position: str) -> int:
    # "subject" is the noun itself; "final" is the token whose next-token prediction is the verb.
    # In the simple family these coincide (the subject is the last token).
    return SUBJECT_POS if position == "subject" else family_length - 1


@torch.no_grad()
def family_effects(
    model: PreTrainedModel,
    tgt: Tensor,
    src: Tensor,
    target_plural: bool,
    site: int,
    pos: int,
    directions: Sequence[Intervention],
    sg_id: int,
    pl_id: int,
) -> dict[str, Tensor]:
    # Per-example logit diffs oriented for the TARGET sentence (correct minus incorrect), so a
    # negative patched value means the patch flipped the verb preference to the partner's number.
    sign = -1.0 if target_plural else 1.0

    def ld(lg: Tensor) -> Tensor:
        return sign * (lg[:, sg_id] - lg[:, pl_id]).float().cpu()

    out = {"clean": ld(last_logits(model, tgt))}
    src_acts = capture(model, src, [site])[site]
    for d in directions:
        out[f"{d.name}:ablate"] = ld(last_logits(model, tgt, site, d.ablate([pos])))
        out[f"{d.name}:patch"] = ld(last_logits(model, tgt, site, d.patch_from(src_acts, [pos])))
    return out


@torch.no_grad()
def direction_effects(
    model: PreTrainedModel,
    pairs: Sequence[MinimalPair],
    site: int,
    position: str,
    directions: Sequence[Intervention],
    sg_id: int,
    pl_id: int,
    batch_size: int,
    device: str,
) -> dict[str, dict[str, dict[str, float]]]:
    # Returns condition -> direction -> {clean, ablated, drop, flip_rate, n}. drop is
    # 1 - mean(ablated)/mean(clean): a ratio of means, so near-zero clean pairs cannot dominate.
    sums: dict[str, dict[str, Tensor]] = {}
    for family in FAMILIES:
        fam, sg, pl = family_tokens(pairs, family)
        if not fam:
            continue
        pos = position_index(sg.shape[1], position)
        for target_plural, (tgt_all, src_all) in ((False, (sg, pl)), (True, (pl, sg))):
            for i in range(0, len(fam), batch_size):
                eff = family_effects(model, tgt_all[i : i + batch_size].to(device), src_all[i : i + batch_size].to(device),
                                     target_plural, site, pos, directions, sg_id, pl_id)
                conds = [(p.plural if target_plural else p.singular).condition for p in fam[i : i + batch_size]]
                for j, c in enumerate(conds):
                    acc = sums.setdefault(c, {})
                    for k, v in eff.items():
                        acc.setdefault(k, []).append(v[j])
    table: dict[str, dict[str, dict[str, float]]] = {}
    for c, acc in sums.items():
        clean = torch.stack(acc["clean"])
        table[c] = {}
        for d in directions:
            abl = torch.stack(acc[f"{d.name}:ablate"])
            pat = torch.stack(acc[f"{d.name}:patch"])
            table[c][d.name] = {
                "n": len(clean),
                "clean_ld": clean.mean().item(),
                "ablated_ld": abl.mean().item(),
                "drop": 1.0 - abl.mean().item() / clean.mean().item(),
                "ablated_accuracy": (abl > 0).float().mean().item(),
                "patched_ld": pat.mean().item(),
                "flip_rate": (pat < 0).float().mean().item(),
            }
    return table
