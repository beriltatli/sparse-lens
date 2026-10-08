import argparse
import json
from pathlib import Path

from config import ROOT
from data.templates import CONDITIONS


def probe_vs_causal(baselines: dict, site: int, position: str) -> list[dict]:
    # One row per condition: what the probe decodes beside what removing or transplanting the same
    # direction does. Random-direction columns are the mean and the worst case over all draws, so a
    # single lucky random direction cannot hide behind an average.
    r = baselines["per_site"][str(site)][position]
    n_rand = baselines["n_random"]
    rows = []
    for c in CONDITIONS:
        e = r["effects"][c]
        rand_drop = [e[f"rand{i}"]["drop"] for i in range(n_rand)]
        rand_flip = [e[f"rand{i}"]["flip_rate"] for i in range(n_rand)]
        rows.append({
            "condition": c,
            "probe_acc": r["probe_accuracy_eval"][c],
            "probe_drop": e["probe"]["drop"], "probe_flip": e["probe"]["flip_rate"],
            "dom_drop": e["dom"]["drop"], "dom_flip": e["dom"]["flip_rate"],
            "rand_drop_mean": sum(rand_drop) / n_rand, "rand_drop_absmax": max(abs(x) for x in rand_drop),
            "rand_flip_max": max(rand_flip),
            "clean_ld": e["dom"]["clean_ld"],
        })
    return rows


def format_probe_vs_causal(baselines: dict, site: int, position: str) -> str:
    r = baselines["per_site"][str(site)][position]
    ce = r["general_ce_increase"]
    lines = [
        f"site resid_pre[{site}], {position} position; fitted on select, measured on eval",
        f"{'condition':14s} {'probe acc':>9s} | {'probe drop':>10s} {'flip':>5s} | {'DoM drop':>8s} {'flip':>5s} | "
        f"{'rand drop':>9s} {'|max|':>6s} {'flip max':>8s} | {'clean LD':>8s}",
    ]
    for row in probe_vs_causal(baselines, site, position):
        lines.append(
            f"{row['condition']:14s} {row['probe_acc']:9.3f} | {row['probe_drop']:10.2f} {row['probe_flip']:5.2f} | "
            f"{row['dom_drop']:8.2f} {row['dom_flip']:5.2f} | {row['rand_drop_mean']:9.3f} {row['rand_drop_absmax']:6.3f} "
            f"{row['rand_flip_max']:8.3f} | {row['clean_ld']:8.2f}")
    rand_ce = [ce[f"rand{i}"] for i in range(baselines["n_random"])]
    lines.append(f"general-text CE increase (nats; clean {r['clean_ce']:.4f}): probe {ce['probe']:.4f}, DoM {ce['dom']:.4f}, "
                 f"PC1 {ce['pc1']:.4f}, random mean {sum(rand_ce) / len(rand_ce):.4f}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", type=int, required=True)
    ap.add_argument("--position", choices=["subject", "final"], required=True)
    args = ap.parse_args()
    data = json.loads((ROOT / "results" / "baselines.json").read_text())
    print(format_probe_vs_causal(data, args.site, args.position))
