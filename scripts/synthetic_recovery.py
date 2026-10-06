import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from config import load_config
from device import pick_device
from evaluate.provenance import write_result
from sae.model import SAE
from sae.train import TrainConfig, live_mask, train_sae
from synthetic.recovery import score_recovery
from synthetic.superposition import SuperpositionGenerator


def fvu(x: torch.Tensor, recon: torch.Tensor) -> float:
    return ((x - recon).pow(2).sum() / (x - x.mean(0)).pow(2).sum()).item()


def main() -> None:
    cfg = load_config()
    s = cfg["synthetic"]
    torch.manual_seed(cfg["seed"])
    device = pick_device()
    gen = SuperpositionGenerator(s["d"], s["n_true"], s["p_min"], s["p_max"], s["noise_std"], cfg["seed"])
    # Eval data comes from a separately seeded generator with the same ground truth, so it is
    # never seen in training.
    eval_gen = SuperpositionGenerator(s["d"], s["n_true"], s["p_min"], s["p_max"], s["noise_std"], cfg["seed"])
    eval_gen.gen.manual_seed(cfg["seed"] + 1)
    # Data is always generated on CPU so both machines see bit-identical samples.
    x_eval = eval_gen.sample(s["eval_samples"]).acts.to(device)

    def batches():
        while True:
            yield gen.sample(s["batch_size"]).acts.to(device)

    rows = {}
    runs = [("topk", None)] + [("l1", c) for c in s["l1_coeffs"]]
    for kind, l1_coeff in runs:
        name = kind if l1_coeff is None else f"l1@{l1_coeff:g}"
        sae = SAE(s["d"], s["dict_size"], kind, k=s["topk_k"] if kind == "topk" else None, seed=cfg["seed"]).to(device)
        tcfg = TrainConfig(steps=s["steps"], lr=s["lr"], l1_coeff=l1_coeff or 0.0,
                           l1_warmup_frac=s["l1_warmup_frac"], dead_window_tokens=10 * s["batch_size"],
                           log_every=500)
        t0 = time.perf_counter()
        log = train_sae(sae, batches(), tcfg)
        secs = time.perf_counter() - t0
        with torch.no_grad():
            recon, acts = sae(x_eval)
        live = live_mask(sae, x_eval)
        rec = score_recovery(gen.directions, sae.W_dec.detach().cpu(), live.cpu(), s["match_threshold"])
        l0 = (acts > 0).sum(dim=1).float()
        rows[name] = {
            **rec.__dict__,
            "fvu": fvu(x_eval, recon),
            "l0_median": l0.median().item(),
            "l0_p95": l0.quantile(0.95).item(),
            "train_seconds": round(secs, 1),
            "live_frac_curve": dict(zip(log.step, log.live_frac)),
        }
        print(f"{name:9s} mmcs={rec.mmcs:.4f} found={rec.n_found}/{rec.n_true} live={rec.n_live}/{s['dict_size']} "
              f"unmatched_live={rec.n_unmatched_live} fvu={rows[name]['fvu']:.4f} "
              f"l0 median={rows[name]['l0_median']:.0f} p95={rows[name]['l0_p95']:.0f} ({secs:.0f}s)")

    # Two reference dictionaries for the same score. PCA reconstructs near-perfectly with d dense
    # components yet cannot point at 4x as many features; random rows show the chance level of
    # max-cos with dict_size candidates in d dimensions.
    x_eval = x_eval.cpu()
    xc = x_eval - x_eval.mean(0)
    _, _, v = torch.linalg.svd(xc, full_matrices=False)
    pca_recon = xc @ v.T @ v + x_eval.mean(0)
    pca_dirs = torch.cat([v, -v])  # PCA axes are unsigned; give PCA both signs
    rand_dirs = torch.randn(s["dict_size"], s["d"], generator=torch.Generator().manual_seed(cfg["seed"] + 2))
    all_live = lambda n: torch.ones(n, dtype=torch.bool)
    for name, dirs, recon_fvu in (("pca", pca_dirs, fvu(x_eval, pca_recon)), ("random", rand_dirs, None)):
        rec = score_recovery(gen.directions, dirs, all_live(len(dirs)), s["match_threshold"])
        rows[name] = {**rec.__dict__, "fvu": recon_fvu}
        print(f"{name:6s} mmcs={rec.mmcs:.4f} found={rec.n_found}/{rec.n_true} fvu={recon_fvu}")

    passed = {k: r["mmcs"] > s["mmcs_threshold"] and r["n_found"] == s["n_true"]
              for k, r in rows.items() if k not in ("pca", "random")}
    print("pass:", passed, f"(expected L0 of generator = {gen.expected_l0:.2f})")
    write_result("synthetic_recovery", {"config": s, "expected_l0": gen.expected_l0, "rows": rows, "pass": passed},
                 device=device)


if __name__ == "__main__":
    main()
