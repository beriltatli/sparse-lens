import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from config import ROOT
from data.templates import CONDITIONS

# One colour per method in every figure; references are grey.
DOM, PROBE, SAE = "#257de0", "#f47230", "#00b894"
SUBJECT, FINAL = "#6a4ce2", "#008a17"  # token positions, not methods
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
REF = {"color": MUTED, "lw": 1.5, "ls": (0, (6, 4))}

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "lines.solid_capstyle": "round",
})

# In `simple` the subject is the final token, so it cannot separate the two positions.
SEPARATED = [c for c in CONDITIONS if c != "simple"]


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def mean_over(effects: dict, name: str, key: str) -> float:
    return sum(effects[c][name][key] for c in SEPARATED) / len(SEPARATED)


def behaviour() -> None:
    d = load("behave")["conditions"]
    stats = [d[c]["is/are"] for c in CONDITIONS]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ys = range(len(CONDITIONS))
    means = [s["logit_diff_mean"] for s in stats]
    errs = [[m - s["logit_diff_ci95"][0] for m, s in zip(means, stats)], [s["logit_diff_ci95"][1] - m for m, s in zip(means, stats)]]
    ax.barh(ys, means, height=0.55, color="#9c9c9c", xerr=errs, error_kw={"ecolor": INK, "elinewidth": 1})
    for y, m, s in zip(ys, means, stats):
        ax.text(m + 0.18, y, f"{s['accuracy']:.1%}", va="center")
    ax.set_yticks(ys, CONDITIONS)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0, 5.6), xlabel="mean logit difference, correct minus incorrect verb (95% CI)",
           title="GPT-2 small prefers the correct verb (label: accuracy)")
    save(fig, "behaviour")


def layer_sweep() -> None:
    d = load("layer_sweep")
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for pos, color, label in ((d["subject_pos"], SUBJECT, "subject token"), (-1, FINAL, "final token")):
        ys = [[row[pos] for row in d["conditions"][c]["normalized_effect"]] for c in SEPARATED]
        for y in ys:
            ax.plot(range(len(y)), y, color=color, alpha=0.25, lw=1)
        ax.plot(range(13), [sum(v) / len(v) for v in zip(*ys)], color=color, lw=2, label=f"{label} (mean)")
    ax.set(xlabel="site (resid_pre of block)", ylabel="share of the effect carried", xticks=range(13),
           title="Subject number moves from the subject to the final token")
    ax.legend(loc="center left")
    save(fig, "layer_sweep")


def decode_vs_cause() -> None:
    d = load("baselines")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    for ax, pos in zip(axes, d["positions"]):
        rows = [d["per_site"][str(s)][pos] for s in d["sites"]]
        ax.plot(d["sites"], [sum(r["probe_accuracy_eval"][c] for c in SEPARATED) / len(SEPARATED) for r in rows],
                color=INK, lw=2, label="probe reads the number (accuracy)")
        for n, color, label in (("dom", DOM, "DoM patch flips the verb"), ("probe", PROBE, "probe patch flips the verb")):
            ax.plot(d["sites"], [mean_over(r["effects"], n, "flip_rate") for r in rows], color=color, lw=2, label=label)
        ax.plot(d["sites"], [max(mean_over(r["effects"], f"rand{i}", "flip_rate") for i in range(d["n_random"])) for r in rows],
                label="random patch, max of 10", **REF)
        ax.set(title=f"{pos} token", xlabel="site (resid_pre of block)", xticks=d["sites"], ylim=(-0.02, 1.04))
    axes[0].set_ylabel("fraction of sentences")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), fontsize=9)
    save(fig, "decode_vs_cause")


def sae_flip() -> None:
    d = load("sae_effects")
    ms, ra = d["config"]["n_latents"], d["config"]["random_at"]
    cells = [(s, p) for s in d["per_site"] for p in ("subject", "final")]
    fig, axes = plt.subplots(1, len(cells), figsize=(13, 3.5), sharey=True)
    for ax, (s, p) in zip(axes, cells):
        e = d["per_site"][s][p]["effects"]
        ax.axhline(mean_over(e, "full_residual", "flip_rate"), label="whole residual (ceiling)", **REF)
        ax.axhline(mean_over(e, "dom", "flip_rate"), color=DOM, lw=2, label="DoM direction")
        ax.plot(ms, [mean_over(e, f"top{m}", "flip_rate") for m in ms], "o-", color=SAE, lw=2, ms=8, mec="white", mew=1.5,
                label="top m SAE latents")
        ax.plot(ra, [max(mean_over(e, f"rand{m}_{i}", "flip_rate") for i in range(d["config"]["n_random_sets"])) for m in ra],
                "x", color=INK, ms=7, label="m random latents, max of 10")
        ax.set(title=f"site {s}, {p} token", xlabel="latents patched (m)", ylim=(-0.04, 1.02))
        ax.set_xscale("log", base=2)
        ax.set_xticks(ms, ms)
        ax.minorticks_off()
    axes[0].set_ylabel("flip rate")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.09), fontsize=9)
    save(fig, "sae_flip")


def latent_profile() -> None:
    d = load("latent_profile")["per_site"]["9"]["final"]
    cols = [(c, n) for c in SEPARATED for n in ("singular", "plural")]
    rows = (("2391", "2391: subject is plural"), ("4366", "4366: this token is a plural noun"))
    vals = [[d[k][c][n]["mean"] for c, n in cols] for k, _ in rows]
    fig, ax = plt.subplots(figsize=(11, 2.1))
    ax.imshow(vals, cmap=BLUES, vmin=0, vmax=6, aspect="auto")
    for i, row in enumerate(vals):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v > 3.2 else INK)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    for j in range(len(cols) + 1):
        ax.axvline(j - 0.5, color="white", lw=2 if j % 2 else 7)
    ax.axhline(0.5, color="white", lw=2)
    ax.set_yticks(range(2), [label for _, label in rows], color=INK)
    ax.set_xticks(range(len(cols)), ["sg" if n == "singular" else "pl" for _, n in cols])
    for k, c in enumerate(SEPARATED):
        ax.text(2 * k + 0.5, 2.05, c, ha="center", va="center", color=INK, fontsize=9)
    ax.set_title("Mean activation at the final token, site 9, by subject number (sg / pl)")
    save(fig, "latent_profile")


def synthetic() -> None:
    d = load("synthetic_recovery")
    names = list(d["rows"])
    labels = {"topk": "top-k SAE", "pca": "PCA", "random": "random"}
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    found = [d["rows"][n]["n_found"] for n in names]
    ax.barh(range(len(names)), found, height=0.55, color=SAE)
    for y, v in enumerate(found):
        ax.text(v + 4, y, str(v), va="center")
    n_true = d["config"]["n_true"]
    ax.set_yticks(range(len(names)), [labels.get(n, n.replace("l1@", "L1 SAE, ")) for n in names])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0, 285), xlabel=f"true features found, out of {n_true}", title="Recovery of known features from synthetic superposition")
    save(fig, "synthetic_recovery")


if __name__ == "__main__":
    for draw in (behaviour, layer_sweep, decode_vs_cause, sae_flip, latent_profile, synthetic):
        draw()
