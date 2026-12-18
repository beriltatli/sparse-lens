import torch

from collect.positions import POSITIONS, sentence_acts
from config import load_config
from data.templates import CONDITIONS, generate_pairs
from device import pick_device
from evaluate.provenance import write_result
from patch.harness import load_model
from scripts.sae_effects import encode_cpu, load_sae

# Top two DoM-ranked latents of each site (results/sae_effects.json). Post hoc: chosen after seeing
# the effects, to ask whether they track the subject's number or that of the nearest noun.
LATENTS = {4: [3220, 4018], 9: [2391, 4366]}


def main() -> None:
    cfg = load_config()
    device = pick_device()
    model, tok = load_model(cfg["model"], device)
    pairs, _ = generate_pairs(tok, cfg["data"]["pairs_per_family"], cfg["data"]["select_frac"], cfg["seed"])
    evals = [p for p in pairs if p.split == "eval"]
    acts, plural, conds, _ = sentence_acts(model, evals, list(LATENTS), cfg["baselines"]["batch_size"], device)
    masks = {c: torch.tensor([x == c for x in conds]) for c in CONDITIONS}
    out: dict = {}
    for si, (site, idx) in enumerate(LATENTS.items()):
        sae = load_sae(site, cfg["sae"], acts.shape[-1], device)
        for pi, pos in enumerate(POSITIONS):
            lat = encode_cpu(sae, acts[:, si, pi], device)[:, idx]
            for j, latent in enumerate(idx):
                print(f"\nsite {site} latent {latent}, {pos} position (eval): fires / mean, by subject number")
                for c, m in masks.items():
                    cell = {}
                    for name, sel in (("singular", m & ~plural), ("plural", m & plural)):
                        a = lat[sel, j]
                        cell[name] = {"n": len(a), "fires": (a > 0).float().mean().item(), "mean": a.mean().item()}
                    out.setdefault(site, {}).setdefault(pos, {}).setdefault(latent, {})[c] = cell
                    print(f"  {c:14s} sg {cell['singular']['fires']:.2f} / {cell['singular']['mean']:5.2f}   "
                          f"pl {cell['plural']['fires']:.2f} / {cell['plural']['mean']:5.2f}")
    write_result("latent_profile", {"latents": LATENTS, "split": "eval", "per_site": out}, device=device)


if __name__ == "__main__":
    main()
