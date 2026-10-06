import json
from pathlib import Path

import torch

from behave.agreement import family_tokens, score_sentences, verb_ids
from behave.layer_sweep import interchange_sweep
from behave.metric import summarize
from config import load_config
from data.minimality import assert_disjoint_splits, assert_fixed_length_per_family, assert_minimal
from data.templates import CONDITIONS, SUBJECT_POS, generate_pairs
from device import pick_device
from evaluate.provenance import write_result
from patch.harness import identity_patch_error, load_model, n_sites


def main() -> None:
    cfg = load_config()
    torch.manual_seed(cfg["seed"])
    device = pick_device()
    model, tok = load_model(cfg["model"], device)
    pairs, _ = generate_pairs(tok, cfg["data"]["pairs_per_family"], cfg["data"]["select_frac"], cfg["seed"])
    for p in pairs:
        assert_minimal(p)
    assert_fixed_length_per_family(pairs)
    assert_disjoint_splits(pairs)

    _, sg, _ = family_tokens(pairs, "pp2")
    identity = {s: identity_patch_error(model, sg[:32].to(device), s) for s in range(n_sites(model))}
    worst = max(identity.values())
    print(f"identity patch: max |dlogit| over {len(identity)} sites = {worst:.3g} (tol {cfg['patch']['identity_tol']})")
    if worst > cfg["patch"]["identity_tol"]:
        raise SystemExit("identity patch failed; no ablation result from this harness means anything")

    bs = cfg["behave"]["batch_size"]
    scores = score_sentences(model, tok, pairs, cfg["data"]["verb_pairs"], bs, device)
    primary = "/".join(cfg["data"]["primary_verb_pair"])
    table: dict[str, dict] = {}
    for c in CONDITIONS:
        rows = [s for s in scores if s.condition == c]
        table[c] = {vp: summarize(torch.tensor([r.logit_diff[vp] for r in rows])) for vp in rows[0].logit_diff}
        for number, flag in (("singular_subject", False), ("plural_subject", True)):
            table[c][f"{primary}:{number}"] = summarize(torch.tensor([r.logit_diff[primary] for r in rows if r.plural == flag]))
    excluded = {c: f"{primary} accuracy {t[primary]['accuracy']:.3f} < {cfg['behave']['min_accuracy']}"
                for c, t in table.items() if t[primary]["accuracy"] < cfg["behave"]["min_accuracy"]}

    print(f"\n{'condition':15s} {'acc':>6s} {'95% CI':>15s} {'mean LD':>8s} {'median':>7s} {'acc sg':>7s} {'acc pl':>7s}"
          f" {'was/were':>8s} {'has/have':>8s}")
    for c, t in table.items():
        p = t[primary]
        print(f"{c:15s} {p['accuracy']:6.3f} [{p['accuracy_ci95'][0]:.3f},{p['accuracy_ci95'][1]:.3f}] "
              f"{p['logit_diff_mean']:8.2f} {p['logit_diff_median']:7.2f} "
              f"{t[primary + ':singular_subject']['accuracy']:7.3f} {t[primary + ':plural_subject']['accuracy']:7.3f} "
              f"{t['was/were']['accuracy']:8.3f} {t['has/have']['accuracy']:8.3f}")
    print("excluded:", excluded or "none")

    sg_id, pl_id = verb_ids(tok, cfg["data"]["primary_verb_pair"])
    sweep = interchange_sweep(model, pairs, sg_id, pl_id, bs, device)
    print(f"\nlayer sweep, normalized interchange effect ({primary}); rows = resid_pre site, "
          f"S = subject position {SUBJECT_POS}, F = final position")
    print("site " + " ".join(f"{c[:11]:>11s}" for c in CONDITIONS))
    for site in range(n_sites(model)):
        cells = []
        for c in CONDITIONS:
            eff = sweep[c]["normalized_effect"][site]
            cells.append(f"{eff[SUBJECT_POS]:5.2f}/{eff[-1]:5.2f}")
        print(f"{site:4d} " + " ".join(f"{x:>11s}" for x in cells))

    write_result("behave", {"verb_pairs": cfg["data"]["verb_pairs"], "primary": primary,
                            "identity_patch_max_abs": identity, "conditions": table, "excluded": excluded},
                 device=device)
    write_result("layer_sweep", {"verb_pair": primary, "subject_pos": SUBJECT_POS, "sites": "resid_pre[0..12]",
                                 "conditions": sweep}, device=device)
    (Path(__file__).resolve().parents[1] / "results" / "sentence_scores.jsonl").write_text(
        "".join(json.dumps(s.__dict__) + "\n" for s in scores))


if __name__ == "__main__":
    main()
