from collections.abc import Sequence

import torch
from torch import Tensor
from transformers import PreTrainedModel

from data.templates import FAMILIES, MinimalPair
from behave.agreement import family_tokens
from patch.harness import capture, last_logits, n_sites, patch_from


@torch.no_grad()
def interchange_sweep(
    model: PreTrainedModel,
    pairs: Sequence[MinimalPair],
    sg_id: int,
    pl_id: int,
    batch_size: int,
    device: str,
) -> dict[str, dict]:
    # For each family, site and position: patch the partner sentence's residual at that one
    # position into the target and record how far the singular-minus-plural verb logit moves.
    # Measured as logit(is) - logit(are), then signed so that movement toward the partner is
    # positive; 1.0 means the patch fully turned the target into its partner, 0 means no effect.
    sites = list(range(n_sites(model)))
    out: dict[str, dict] = {}
    for family in FAMILIES:
        fam, sg, pl = family_tokens(pairs, family)
        if not fam:
            continue
        length = sg.shape[1]
        # Accumulate numerator/denominator sums per target condition: ratio of means, because
        # pairs whose clean and partner logit diffs nearly coincide would dominate a mean of ratios.
        num: dict[str, Tensor] = {}
        den: dict[str, float] = {}
        count: dict[str, int] = {}
        for target_plural, (tgt_all, src_all) in ((False, (sg, pl)), (True, (pl, sg))):
            for i in range(0, len(fam), batch_size):
                tgt, src = tgt_all[i : i + batch_size].to(device), src_all[i : i + batch_size].to(device)
                conds = [(p.plural if target_plural else p.singular).condition for p in fam[i : i + batch_size]]

                def fixed_ld(lg: Tensor) -> Tensor:
                    return (lg[:, sg_id] - lg[:, pl_id]).float().cpu()

                # Orient so movement toward the partner is positive in both directions; without
                # this the sg<-pl sums (negative) and pl<-sg sums (positive) cancel when pooled.
                sign = 1.0 if target_plural else -1.0
                clean = fixed_ld(last_logits(model, tgt))
                source = fixed_ld(last_logits(model, src))
                src_acts = capture(model, src, sites)
                effect = torch.zeros(len(sites), length, len(tgt))
                for s in sites:
                    for pos in range(length):
                        effect[s, pos] = sign * (fixed_ld(last_logits(model, tgt, s, patch_from(src_acts[s], [pos]))) - clean)
                del src_acts
                for c in set(conds):
                    m = torch.tensor([cc == c for cc in conds])
                    num[c] = num.get(c, torch.zeros(len(sites), length)) + effect[:, :, m].sum(-1)
                    den[c] = den.get(c, 0.0) + (sign * (source - clean))[m].sum().item()
                    count[c] = count.get(c, 0) + int(m.sum())
        for c in num:
            out[c] = {"family": family, "length": length,
                      "normalized_effect": (num[c] / den[c]).tolist(),
                      # the normalizer; a ratio over a near-zero denominator is not an effect size
                      "mean_partner_minus_clean": den[c] / count[c], "n": count[c]}
    return out
