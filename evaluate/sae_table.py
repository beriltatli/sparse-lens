import json

from config import ROOT
from data.templates import CONDITIONS

# In `simple` the subject is the final token, so it cannot separate the two positions.
SEPARATED = [c for c in CONDITIONS if c != "simple"]
ATTRACTOR = [c for c in CONDITIONS if c.endswith("attractor")]


def mean_effect(effects: dict, name: str, key: str, conditions: list[str]) -> float:
    return sum(effects[c][name][key] for c in conditions) / len(conditions)


def rows(cell: dict, n_latents: list[int], random_at: list[int], n_random_sets: int) -> list[dict]:
    e = cell["effects"]
    names = ["full_residual", "dom", *[f"top{m}" for m in n_latents], "all_latents"]
    names += [n for n in e["simple"] if n.endswith("_ns")]
    out = [{"edit": n, "flip": mean_effect(e, n, "flip_rate", SEPARATED), "drop": mean_effect(e, n, "drop", SEPARATED),
            "drop_attractor": mean_effect(e, n, "drop", ATTRACTOR), "ce": cell["general_ce_increase"].get(n)} for n in names]
    for m in random_at:
        # Worst case over the sets, so one strong random set cannot hide behind the average.
        worst = lambda k, cs: max((mean_effect(e, f"rand{m}_{i}", k, cs) for i in range(n_random_sets)), key=abs)
        out.append({"edit": f"random{m} (max)", "flip": worst("flip_rate", SEPARATED), "drop": worst("drop", SEPARATED),
                    "drop_attractor": worst("drop", ATTRACTOR), "ce": None})
    return out


def format_markdown(d: dict) -> str:
    c = d["config"]
    lines = []
    for site, cells in d["per_site"].items():
        for pos in ("subject", "final"):
            lines += [f"\nsite {site}, {pos} position (splicing in the SAE costs {cells['splice_ce_increase']:.3f} nats; "
                      f"latents carry {cells[pos]['dom_share_total']:.0%} of the DoM difference)\n",
                      "| edit | flip | drop | drop, attractors | text loss |", "|---|---|---|---|---|"]
            for r in rows(cells[pos], c["n_latents"], c["random_at"], c["n_random_sets"]):
                ce = "" if r["ce"] is None else f"{r['ce']:+.4f}"
                lines.append(f"| {r['edit']} | {r['flip']:.3f} | {r['drop']:.2f} | {r['drop_attractor']:.2f} | {ce} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_markdown(json.loads((ROOT / "results" / "sae_effects.json").read_text())))
