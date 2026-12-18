import torch

from baselines.diff_of_means import diff_of_means
from baselines.linear_probe import fit_probe, probe_accuracy
from baselines.random_dirs import random_directions
from behave.agreement import verb_ids
from causal.direction_effects import Direction, direction_effects
from collect.positions import POSITIONS, sentence_acts
from collect.stream import site_acts
from config import load_config
from data.minimality import assert_disjoint_splits, assert_minimal
from data.templates import CONDITIONS, generate_pairs
from device import pick_device
from evaluate.general_loss import load_general_text, mean_ce, text_tokens
from evaluate.provenance import write_result
from patch.directional import set_projection, unit
from patch.harness import load_model, n_sites

ATTRACTOR = ("pp_attractor", "pp2_attractor", "rc_attractor")


def main() -> None:
    cfg = load_config()
    b = cfg["baselines"]
    torch.manual_seed(cfg["seed"])
    device = pick_device()
    model, tok = load_model(cfg["model"], device)
    pairs, _ = generate_pairs(tok, cfg["data"]["pairs_per_family"], cfg["data"]["select_frac"], cfg["seed"])
    for p in pairs:
        assert_minimal(p)
    assert_disjoint_splits(pairs)
    # Everything fitted (directions, probes, ablation means) comes from `select`; every effect
    # and probe accuracy is measured on `eval`. The two never share a pair or a subject noun.
    select = [p for p in pairs if p.split == "select"]
    evals = [p for p in pairs if p.split == "eval"]
    assert not {p.pair_id for p in select} & {p.pair_id for p in evals}

    sites = list(range(n_sites(model)))
    sg_id, pl_id = verb_ids(tok, cfg["data"]["primary_verb_pair"])
    a_sel, y_sel, _, _ = sentence_acts(model, select, sites, b["batch_size"], device)
    a_ev, y_ev, c_ev, _ = sentence_acts(model, evals, sites, b["batch_size"], device)
    c_ev_t = {c: torch.tensor([x == c for x in c_ev]) for c in CONDITIONS}

    g = b["general_text"]
    gen = text_tokens(tok, load_general_text(g), g["n_seq"], g["seq_len"])
    clean_ce = mean_ce(model, gen, g["batch_size"], device)

    def gen_acts_at(site: int) -> torch.Tensor:
        # One site at a time: all 13 at once is ~330 MB of activations on top of the model, which
        # pushed the 8 GB laptop into swap. Position 0 (<|endoftext|>) is GPT-2's attention sink,
        # with a norm hundreds of times the others; it is excluded from PC1, from the
        # general-text means, and from the ablation itself.
        return torch.cat([site_acts(model, x.to(device), site).cpu() for x in gen.split(g["batch_size"])])

    rand = random_directions(b["n_random"], a_sel.shape[-1], cfg["seed"] + 7)
    print(f"select sentences {len(y_sel)}, eval sentences {len(y_ev)}, general-text tokens "
          f"{gen[:, 1:].numel()}, clean CE {clean_ce:.4f} nats")

    out: dict = {}
    for site in sites:
        site_gen = gen_acts_at(site)
        centered = site_gen - site_gen.mean(0)
        pc1 = torch.linalg.eigh(centered.T @ centered / len(centered)).eigenvectors[:, -1]
        for pi, position in enumerate(POSITIONS):
            x, x_ev = a_sel[:, site, pi], a_ev[:, site, pi]
            dom = diff_of_means(x, y_sel)
            probe = fit_probe(x, y_sel, b["probe_l2"], b["probe_steps"])
            us = {"dom": unit(dom), "probe": probe.direction(), "pc1": pc1,
                  **{f"rand{i}": r for i, r in enumerate(rand)}}
            dirs = [Direction(n, u, (x @ u).mean().item()) for n, u in us.items()]
            effects = direction_effects(model, evals, site, position, dirs, sg_id, pl_id, b["batch_size"], device)
            # General-text damage uses the mean projection on general text, not the agreement
            # mean: mean ablation means "replace with this distribution's typical value".
            d_ce = {}
            for n, u in us.items():
                mu_gen = (site_gen @ u).mean().item()
                d_ce[n] = mean_ce(model, gen, g["batch_size"], device, site, set_projection(u, mu_gen, slice(1, None))) - clean_ce
            out.setdefault(site, {})[position] = {
                "dom_norm": dom.norm().item(),
                "cos_dom_probe": torch.dot(us["dom"], us["probe"]).item(),
                "probe_accuracy_eval": {c: probe_accuracy(probe, x_ev[m], y_ev[m]) for c, m in c_ev_t.items()},
                "probe_accuracy_eval_all": probe_accuracy(probe, x_ev, y_ev),
                "effects": effects,
                "general_ce_increase": d_ce,
                "clean_ce": clean_ce,
            }
        del site_gen, centered
        if device == "mps":
            torch.mps.empty_cache()

    def rand_stat(row: dict, cond: str, key: str) -> tuple[float, float]:
        vals = torch.tensor([row["effects"][cond][f"rand{i}"][key] for i in range(b["n_random"])])
        return vals.mean().item(), vals.abs().max().item()

    for position in POSITIONS:
        print(f"\n[{position} position] drop = 1 - ablated/clean logit diff (eval split); flip = patch flip rate; "
              f"dCE = general-text CE increase, nats")
        print(f"{'site':>4} {'probe':>6} {'cos':>5} | {'dom drop':>8} {'att':>6} | {'prb drop':>8} {'att':>6} | "
              f"{'rnd drop':>8} {'max':>5} | {'dom flp':>7} {'prb flp':>7} {'rnd flp':>7} | {'dCE dom':>7} {'prb':>6} {'pc1':>6}")
        for site in sites:
            r = out[site][position]
            e = r["effects"]
            att = lambda n, k: sum(e[c][n][k] for c in ATTRACTOR) / len(ATTRACTOR)
            rmean, rmax = rand_stat(r, "simple", "drop")
            rflip, _ = rand_stat(r, "simple", "flip_rate")
            print(f"{site:4d} {r['probe_accuracy_eval_all']:6.3f} {r['cos_dom_probe']:5.2f} | "
                  f"{e['simple']['dom']['drop']:8.2f} {att('dom', 'drop'):6.2f} | "
                  f"{e['simple']['probe']['drop']:8.2f} {att('probe', 'drop'):6.2f} | "
                  f"{rmean:8.3f} {rmax:5.3f} | "
                  f"{e['simple']['dom']['flip_rate']:7.2f} {e['simple']['probe']['flip_rate']:7.2f} {rflip:7.3f} | "
                  f"{r['general_ce_increase']['dom']:7.4f} {r['general_ce_increase']['probe']:6.4f} "
                  f"{r['general_ce_increase']['pc1']:6.3f}")
    print("columns: drop/flip on the simple condition; 'att' = mean over the three attractor conditions")

    write_result("baselines", {"positions": list(POSITIONS), "sites": sites, "n_random": b["n_random"],
                               "split": {"fit": "select", "eval": "eval"}, "per_site": out}, device=device)


if __name__ == "__main__":
    main()
