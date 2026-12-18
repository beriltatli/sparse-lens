import torch
from safetensors.torch import load_file

from baselines.diff_of_means import diff_of_means
from behave.agreement import verb_ids
from causal.direction_effects import Direction, direction_effects
from causal.latent_effects import FullResidual, LatentSet, ScaledSAE
from collect.positions import POSITIONS, sentence_acts
from collect.stream import site_acts
from config import load_config
from data.minimality import assert_disjoint_splits, assert_minimal
from data.templates import CONDITIONS, generate_pairs
from device import pick_device
from evaluate.general_loss import load_general_text, mean_ce, text_tokens
from evaluate.provenance import write_result
from patch.directional import set_projection, unit
from patch.harness import load_model
from sae.model import SAE
from scripts.train_sae import checkpoint_path
from selection.rank import dom_attribution, random_active_sets


def load_sae(site: int, s: dict, d: int, device: str) -> ScaledSAE:
    state = load_file(checkpoint_path(site))
    scale = state.pop("scale").item()
    sae = SAE(d, s["dict_size"], "topk", k=s["k"])
    sae.load_state_dict(state)
    return ScaledSAE(sae.to(device).requires_grad_(False), scale)


@torch.no_grad()
def encode_cpu(sae: ScaledSAE, x: torch.Tensor, device: str) -> torch.Tensor:
    return torch.cat([sae.encode(c.to(device)).cpu() for c in x.split(1024)])


def free_mps() -> None:
    # Cached blocks of many different batch shapes fragment the pool until the memory cap is hit.
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
        print(f"[mps] live {torch.mps.current_allocated_memory() / 1e9:.2f} GB, "
              f"held {torch.mps.driver_allocated_memory() / 1e9:.2f} GB", flush=True)


def main() -> None:
    cfg = load_config()
    s, b, g = cfg["sae"], cfg["baselines"], cfg["baselines"]["general_text"]
    torch.manual_seed(cfg["seed"])
    device = pick_device()
    model, tok = load_model(cfg["model"], device)
    pairs, _ = generate_pairs(tok, cfg["data"]["pairs_per_family"], cfg["data"]["select_frac"], cfg["seed"])
    for p in pairs:
        assert_minimal(p)
    assert_disjoint_splits(pairs)
    # Latents are ranked and ablation values set on `select`; every effect is measured on `eval`.
    select = [p for p in pairs if p.split == "select"]
    evals = [p for p in pairs if p.split == "eval"]
    sg_id, pl_id = verb_ids(tok, cfg["data"]["primary_verb_pair"])
    a_sel, y_sel, c_sel, _ = sentence_acts(model, select, s["sites"], b["batch_size"], device)
    gen = text_tokens(tok, load_general_text(g), g["n_seq"], g["seq_len"])
    every = slice(1, None)
    clean_ce = mean_ce(model, gen, g["batch_size"], device)

    def ce_increase(site: int, patch) -> float:
        return mean_ce(model, gen, g["batch_size"], device, site, patch) - clean_ce

    not_simple = torch.tensor([c != "simple" for c in c_sel])
    out: dict = {}
    for si, site in enumerate(s["sites"]):
        sae = load_sae(site, s, a_sel.shape[-1], device)
        w_dec = sae.sae.W_dec.detach().cpu()
        gen_x = torch.cat([site_acts(model, x.to(device), site).cpu() for x in gen.split(g["batch_size"])])
        gen_lat_mean = encode_cpu(sae, gen_x, device).mean(0)

        def splice(acts: torch.Tensor) -> torch.Tensor:
            o = acts.clone()
            o[:, every] = sae.reconstruct(acts[:, every])
            return o

        out[site] = {"splice_ce_increase": ce_increase(site, splice)}
        for pi, position in enumerate(POSITIONS):
            x = a_sel[:, si, pi]
            lat = encode_cpu(sae, x, device)
            dom = diff_of_means(x, y_sel)
            score = dom_attribution(lat, y_sel, w_dec, dom, sae.scale)
            order = score.argsort(descending=True)
            mu = lat.mean(0)

            def latents(name: str, idx: torch.Tensor) -> LatentSet:
                return LatentSet(name, sae, idx, mu[idx])

            n_max = max(s["n_latents"])
            interventions = [
                Direction("dom", unit(dom), (x @ unit(dom)).mean().item()),
                *[latents(f"top{m}", order[:m]) for m in s["n_latents"]],
                latents("all_latents", torch.arange(s["dict_size"])),
                FullResidual("full_residual", x.mean(0)),
            ]
            for m in s["random_at"]:
                sets = random_active_sets(lat, order[:n_max], m, s["n_random_sets"], cfg["seed"] + 11)
                interventions += [latents(f"rand{m}_{i}", r) for i, r in enumerate(sets)]
            if position == "final":
                # Post hoc, added after seeing the baselines: in `simple` the final token is the
                # subject itself, so a direction fitted on all conditions can pick up the number of
                # whatever noun is local. The `_ns` edits repeat the fit and ranking without it.
                xn, yn, ln = x[not_simple], y_sel[not_simple], lat[not_simple]
                dom_ns = diff_of_means(xn, yn)
                order_ns = dom_attribution(ln, yn, w_dec, dom_ns, sae.scale).argsort(descending=True)
                interventions.append(Direction("dom_ns", unit(dom_ns), (xn @ unit(dom_ns)).mean().item()))
                interventions += [LatentSet(f"top{m}_ns", sae, order_ns[:m], ln.mean(0)[order_ns[:m]]) for m in s["n_latents"]]
            effects = direction_effects(model, evals, site, position, interventions, sg_id, pl_id, b["batch_size"], device)
            u = unit(dom)
            free_mps()
            d_ce = {"dom": ce_increase(site, set_projection(u, (gen_x @ u).mean().item(), every))}
            for m in s["n_latents"]:
                idx = order[:m]
                d_ce[f"top{m}"] = ce_increase(site, LatentSet("g", sae, idx, gen_lat_mean[idx]).ablate(every))
            free_mps()
            out[site][position] = {
                "dom_share_total": score.sum().item(),
                "top_latents": [{"latent": j, "dom_share": score[j].item(),
                                 "mean_plural": lat[y_sel, j].mean().item(), "mean_singular": lat[~y_sel, j].mean().item(),
                                 "cos_dom": torch.dot(w_dec[j], u).item(), "general_text_mean": gen_lat_mean[j].item()}
                                for j in order[:n_max].tolist()],
                "effects": effects, "general_ce_increase": d_ce,
            }
            print(f"\nsite {site}, {position}: latents carry {score.sum():.2f} of the DoM difference; "
                  f"splice dCE {out[site]['splice_ce_increase']:.4f}")
            print(f"{'edit':14s} {'share':>6s} | {'flip':>5s} {'flip att':>8s} | {'drop':>5s} {'drop att':>8s} | {'dCE':>7s}")
            mean = lambda n, k, cs: sum(effects[c][n][k] for c in cs) / len(cs)
            att = [c for c in CONDITIONS if c.endswith("attractor")]
            names = ["full_residual", "all_latents", "dom", *[f"top{m}" for m in s["n_latents"]]]
            names += [n for n in effects["simple"] if n.endswith("_ns")]
            for n in names:
                share = f"{score[order[:int(n[3:])]].sum():6.2f}" if n in d_ce and n != "dom" else " " * 6
                ce = f"{d_ce[n]:7.4f}" if n in d_ce else " " * 7
                print(f"{n:14s} {share} | {mean(n, 'flip_rate', CONDITIONS):5.2f} {mean(n, 'flip_rate', att):8.2f} | "
                      f"{mean(n, 'drop', CONDITIONS):5.2f} {mean(n, 'drop', att):8.2f} | {ce}")
            for m in s["random_at"]:
                f = [mean(f"rand{m}_{i}", "flip_rate", CONDITIONS) for i in range(s["n_random_sets"])]
                d = [mean(f"rand{m}_{i}", "drop", CONDITIONS) for i in range(s["n_random_sets"])]
                print(f"random x{m:<6d} max flip {max(f):.3f}, mean drop {sum(d) / len(d):.3f}, max |drop| {max(map(abs, d)):.3f}")
        del gen_x
        # After every site, so a crash at the next one does not lose this one.
        write_result("sae_effects", {"config": s, "clean_ce": clean_ce, "split": {"fit": "select", "eval": "eval"},
                                     "per_site": out}, device=device)
    print("flip/drop are unweighted means over the eight conditions; 'att' over the three attractor conditions")


if __name__ == "__main__":
    main()
