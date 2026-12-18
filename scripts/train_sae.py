import argparse
import time

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

from collect.stream import shuffled_batches, site_acts, token_windows, truncate_to_site
from config import ROOT, load_config
from device import pick_device
from evaluate.general_loss import load_general_text, text_tokens
from evaluate.provenance import write_result
from patch.harness import load_model
from sae.model import SAE
from sae.train import TrainConfig, live_mask, train_sae


def checkpoint_path(site: int):
    return ROOT / "checkpoints" / f"gpt2_resid_pre{site}_topk.safetensors"


def main() -> None:
    cfg = load_config()
    s, g = cfg["sae"], cfg["baselines"]["general_text"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", type=int, required=True, choices=s["sites"])
    ap.add_argument("--steps", type=int, help="smoke test only: nothing is written")
    args = ap.parse_args()
    steps = args.steps or s["steps"]
    torch.manual_seed(cfg["seed"])
    device = pick_device()
    model, tok = load_model(cfg["model"], "cpu")
    model = truncate_to_site(model, args.site).to(device)

    t = s["train_text"]
    # Held-out WikiText-2 test text, the same windows the general-text CE uses; never trained on.
    held = torch.cat([site_acts(model, x.to(device), args.site).cpu()
                      for x in text_tokens(tok, load_general_text(g), g["n_seq"], g["seq_len"]).split(t["batch_seqs"])])

    path = hf_hub_download(t["dataset"], t["file"], repo_type="dataset", revision=t["revision"])
    raw = shuffled_batches(model, token_windows(tok, path, t["seq_len"], t["batch_seqs"]), args.site,
                           s["batch_size"], s["buffer_tokens"], device, cfg["seed"])
    first = next(raw)
    # One scalar for the whole run, so the learning rate means the same thing at every site.
    scale = first.shape[1] ** 0.5 / first.norm(dim=1).mean().item()

    def batches():
        yield first * scale
        for x in raw:
            yield x * scale

    sae = SAE(first.shape[1], s["dict_size"], "topk", k=s["k"], seed=cfg["seed"]).to(device)
    t0 = time.perf_counter()

    def progress(step: int, _sae: SAE) -> None:
        if step % 200 == 0:
            print(f"step {step}/{steps} {time.perf_counter() - t0:.0f}s", flush=True)

    log = train_sae(sae, batches(), TrainConfig(steps=steps, lr=s["lr"], log_every=100,
                                                dead_window_tokens=s["dead_window_tokens"]), on_step=progress)
    with torch.no_grad():
        x = held * scale
        recon = torch.cat([sae(c.to(device))[0].cpu() for c in x.split(1024)])
    fvu = ((x - recon).pow(2).sum() / (x - x.mean(0)).pow(2).sum()).item()
    live = torch.stack([live_mask(sae, c.to(device)).cpu() for c in x.split(1024)]).any(0)
    stats = {"site": args.site, "steps": steps, "tokens": steps * s["batch_size"], "scale": scale,
             "heldout_fvu": fvu, "heldout_live_frac": live.float().mean().item(), "final_live_frac": log.live_frac[-1],
             "train_mse": dict(zip(log.step, log.mse)), "live_frac": dict(zip(log.step, log.live_frac))}
    print(f"site {args.site}: held-out FVU {fvu:.4f}, live on {len(x)} held-out tokens {live.float().mean():.3f}, "
          f"live in the last {s['dead_window_tokens']} training tokens {log.live_frac[-1]:.3f}, "
          f"{time.perf_counter() - t0:.0f}s")
    if args.steps:
        return
    checkpoint_path(args.site).parent.mkdir(exist_ok=True)
    save_file({**{k: v.contiguous().cpu() for k, v in sae.state_dict().items()}, "scale": torch.tensor(scale)},
              checkpoint_path(args.site))
    write_result(f"sae_train_site{args.site}", {"config": s, **stats}, device=device)


if __name__ == "__main__":
    main()
