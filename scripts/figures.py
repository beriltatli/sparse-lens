import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import ROOT
from data.templates import CONDITIONS

BLUE, ORANGE, GREEN, GREY = "#2a6fbb", "#d9722e", "#3a8f5c", "#8a8a8a"


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def layer_sweep() -> None:
    d = load("layer_sweep")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    conds = [c for c in CONDITIONS if c != "simple"]  # its subject and final positions coincide
    for pos, color, label in ((d["subject_pos"], BLUE, "subject position"), (-1, ORANGE, "final position")):
        ys = [[row[pos] for row in d["conditions"][c]["normalized_effect"]] for c in conds]
        for y in ys:
            ax.plot(range(len(y)), y, color=color, alpha=0.25, lw=1)
        ax.plot(range(13), [sum(v) / len(v) for v in zip(*ys)], color=color, lw=2.2, label=f"{label} (mean)")
    ax.set(xlabel="resid_pre site", ylabel="normalized interchange effect", xticks=range(13),
           title="Where subject number is carried (thin lines: conditions)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "layer_sweep")


# In `simple` the subject is the final token, so it cannot separate the two positions.
SEPARATED = [c for c in CONDITIONS if c != "simple"]


def mean_over(effects: dict, name: str, key: str) -> float:
    return sum(effects[c][name][key] for c in SEPARATED) / len(SEPARATED)


def decode_vs_cause() -> None:
    d = load("baselines")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, pos in zip(axes, d["positions"]):
        rows = [d["per_site"][str(s)][pos] for s in d["sites"]]
        ax.plot(d["sites"], [sum(r["probe_accuracy_eval"][c] for c in SEPARATED) / len(SEPARATED) for r in rows], color=GREY, lw=2, label="probe accuracy")
        ax.plot(d["sites"], [mean_over(r["effects"], "dom", "flip_rate") for r in rows], color=BLUE, lw=2, label="DoM flip rate")
        ax.plot(d["sites"], [mean_over(r["effects"], "probe", "flip_rate") for r in rows], color=ORANGE, lw=2, label="probe flip rate")
        ax.plot(d["sites"], [max(mean_over(r["effects"], f"rand{i}", "flip_rate") for i in range(d["n_random"])) for r in rows],
                color=GREY, lw=1.2, ls=":", label="random, max of 10")
        ax.set(title=f"{pos} position", xlabel="resid_pre site", xticks=d["sites"], ylim=(-0.02, 1.02))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("fraction")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "decode_vs_cause")


def sae_flip() -> None:
    d = load("sae_effects")
    ms = d["config"]["n_latents"]
    cells = [(s, p) for s in d["per_site"] for p in d["per_site"][s] if p != "splice_ce_increase"]
    fig, axes = plt.subplots(1, len(cells), figsize=(3.4 * len(cells), 3.6), sharey=True)
    for ax, (s, p) in zip(axes, cells):
        e = d["per_site"][s][p]["effects"]
        ax.plot(ms, [mean_over(e, f"top{m}", "flip_rate") for m in ms], "o-", color=GREEN, label="top-m SAE latents")
        for n, c, ls, lab in (("dom", BLUE, "-", "DoM direction"), ("all_latents", GREEN, "--", "all latents"),
                              ("full_residual", GREY, "--", "full residual")):
            ax.axhline(mean_over(e, n, "flip_rate"), color=c, ls=ls, lw=1.4, label=lab)
        ra = d["config"]["random_at"]
        ax.plot(ra, [max(mean_over(e, f"rand{m}_{i}", "flip_rate") for i in range(d["config"]["n_random_sets"])) for m in ra],
                "x", color=ORANGE, label="random latents, max")
        ax.set(title=f"site {s}, {p}", xlabel="latents patched (m)", ylim=(-0.02, 1.02))
        ax.set_xscale("log", base=2)
        ax.set_xticks(ms, ms)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("flip rate, mean over conditions")
    axes[0].legend(frameon=False, fontsize=7)
    save(fig, "sae_flip")


if __name__ == "__main__":
    layer_sweep()
    decode_vs_cause()
    sae_flip()
