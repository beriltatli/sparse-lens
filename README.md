# sparse-lens

[![ci](https://github.com/beriltatli/sparse-lens/actions/workflows/ci.yml/badge.svg)](https://github.com/beriltatli/sparse-lens/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)
![Transformers 4.57](https://img.shields.io/badge/Transformers-4.57-FFD21E?logo=huggingface&logoColor=black)
![Model: GPT-2 small](https://img.shields.io/badge/model-GPT--2%20small-257de0)
![Runs on 8 GB](https://img.shields.io/badge/runs%20on-8%20GB%20laptop-00b894)

Does a sparse autoencoder (SAE) find the features GPT-2 small *uses* for subject-verb agreement, or
only features that correlate with it? This repo compares SAE latents with a difference-of-means (DoM)
direction and a linear probe, on the same sentences, with the same interventions and controls.

![SAE flip rates](figures/sae_flip.png)

**Main findings**

1. A **single SAE latent** out of 6,144 flips the model's verb choice in 56% of sentences (site 4, subject
   token). The DoM direction flips 83%, random latents 1%.
2. The SAE **separates two features that DoM mixes**: "the subject is plural" and "this token is a plural
   noun".
3. A probe can read the subject's number with **95.6% accuracy** at a place where patching its direction
   flips only **1.9%** of sentences. Decodable is not the same as used.

[Results](#results) · [Method](#method) · [Limitations](#limitations) · [Reproduce](#reproduce) · [Layout](#layout)

## Results

Numbers are means over the seven conditions where subject and final token differ (`simple` is
excluded) unless stated otherwise. Probe, DoM and SAE effects are measured on held-out subject nouns;
behaviour and the layer sweep fit nothing and use all sentences.

### GPT-2 small does the task

| condition | example (singular subject) | n | is/are accuracy | mean logit difference |
|---|---|---|---|---|
| `simple` | The old key ___ | 800 | 99.9% | 4.72 |
| `pp_matched` | The old key to the cabinet ___ | 400 | 100.0% | 3.50 |
| `pp_attractor` | The old key to the cabinets ___ | 400 | 99.8% | 2.62 |
| `pp2_matched` | The old key to the cabinet in the office ___ | 400 | 100.0% | 3.33 |
| `pp2_attractor` | The old key to the cabinets in the offices ___ | 400 | 98.0% | 2.09 |
| `rc_matched` | The old key that the critic needs ___ | 400 | 100.0% | 3.68 |
| `rc_attractor` | The old key that the critics need ___ | 400 | 98.8% | 2.76 |
| `long` | The old key, certainly and rather presumably, ___ | 800 | 100.0% | 4.70 |

An attractor is a noun between subject and verb with the opposite number. It lowers the model's
confidence, but rarely its accuracy.

![behaviour](figures/behaviour.png)

### The number signal moves from the subject to the final token

Swapping the subject's residual carries most of the effect up to site 4; the final token carries most
of it from site 9. Thin lines are single conditions.

![layer sweep](figures/layer_sweep.png)

### Decodable is not the same as used

| final token | probe accuracy | probe flip | DoM flip | random flip (max of 10) |
|---|---|---|---|---|
| site 3 | 90.6% | 0.8% | 0.8% | 0.7% |
| site 5 | 93.1% | 1.0% | 0.7% | 0.7% |
| site 7 | 95.6% | 1.9% | 1.5% | 0.7% |
| site 9 | 99.3% | 59.1% | 59.9% | 0.7% |
| site 11 | 99.5% | 91.5% | 98.3% | 0.7% |

At the subject token the probe stays at 100% at every site, while its flip rate falls from 96% at site 2
to under 1% at site 11.

![decode vs cause](figures/decode_vs_cause.png)

### One SAE latent does much of what the DoM direction does

Flip rate when the partner's value is patched in:

| edit | site 4, subject token | site 9, final token |
|---|---|---|
| whole residual (ceiling) | 0.85 | 0.82 |
| DoM direction | 0.83 | 0.60 |
| top SAE latent | 0.56 | 0.42 |
| top 32 SAE latents | 0.74 | 0.52 |
| all 6,144 latents | 0.78 | 0.57 |
| 32 random active latents, strongest of 10 sets | 0.01 | 0.01 |

DoM flips more sentences than any set of latents. All latents together still fall short of the
ceiling, so part of the number signal sits in the SAE's reconstruction error. All cells:
`python -m evaluate.sae_table`.

### The SAE separates two features that DoM mixes

![latent profile](figures/latent_profile.png)

- *Latent 2391, the subject's number.* Fires on 69-100% of plural-subject sentences and at most 2% of
  singular ones, whatever the nearest noun is.
- *Latent 4366, "this token is a plural noun".* In "The old key to the cabinets" it fires on the attractor,
  although the subject is singular. It fires on at most 5% of sentences whose last token is not a noun.

| ablation at site 9, final token | logit difference removed, attractors | flip rate (patch) | text loss (nats) |
|---|---|---|---|
| latent 2391 | 52% | 0.42 | +0.006 |
| DoM | -19% (it rises) | 0.60 | +0.017 |
| DoM refitted without `simple` (post hoc) | 37% | 0.78 | not measured |

DoM raises the logit difference on attractor sentences because it also removes the misleading attractor
signal. The mix comes from how it was fitted: in `simple`, the last token is the subject. A careful
baseline therefore still flips more than the SAE. The refit and the latent profile are post hoc: they
were added after seeing the baseline results and the SAE results, respectively.

### The SAE code recovers known features

On synthetic data with 256 features in 64 dimensions, the top-k SAE finds all of them. The L1 SAE depends
on its coefficient: too low and it finds 76; at 1.0 it finds 256 but leaves 52% of the variance unexplained.

![synthetic recovery](figures/synthetic_recovery.png)

## Method

```mermaid
flowchart LR
    A[2,000 minimal pairs<br/>one token differs] --> B{split by<br/>subject noun}
    B -->|select| C[fit DoM and probe<br/>rank SAE latents]
    W[WikiText-103<br/>10M tokens] --> S[train top-k SAEs<br/>sites 4 and 9]
    S --> C
    B -->|eval| D[ablate / patch<br/>GPT-2 small]
    C --> D
    D --> E[flip rate, drop,<br/>text loss vs controls]
```

**Data.** 2,000 minimal pairs such as "The old key to the cabinets ___" / "The old keys to the
cabinets ___", in five template families. The two sentences of a pair differ in exactly one token,
the subject noun; this is asserted on token ids for every pair. Subject nouns are split in half:
directions, probes, latent rankings and ablation values are fitted on `select`, and every reported
effect is measured on `eval`. No subject noun is in both.

**Metric.** logit(correct verb) - logit(incorrect verb) for is/are at the last token.

**Interventions**, at one site (`resid_pre[l]`, the residual stream entering block `l`) and one
token position:

- *Ablate:* set the direction's projection, or the latents' activations, to its `select` mean.
  `drop` = 1 - ablated / clean logit difference.
- *Patch:* give the sentence its partner's value and change nothing else. `flip` = the fraction of
  sentences whose verb preference switches to the partner's number.

SAE edits add only the change in the chosen latents times their decoder rows. The reconstruction
error stays in place, so an effect cannot come from removing it.

**Controls.** Ten isotropic random directions; ten random sets of latents that are active at the
same position; the general-text loss increase when the same edit is applied to WikiText; and a patch
of the whole residual, which is the ceiling for any edit at that site and position.

**SAE.** Top-k (k = 32, 6,144 latents), trained on residuals from WikiText-103 at sites 4 and 9. The
sites were fixed from the layer sweep before any baseline or SAE result was seen; the rule is in
`config.yaml`. Latents are ranked by their share of the DoM difference.

**Checks.** Patching a run with its own activations, captured in a separate forward pass, must
reproduce the logits at every site. The SAE code must recover known directions from synthetic
superposition before it is used on GPT-2.

## Limitations

- One model, one behaviour, template sentences, one SAE per site and one training seed.
- The SAEs saw 10M tokens, which is small. Held-out unexplained variance is 0.12 at site 4 and 0.18 at site 9;
  replacing the residual with the reconstruction costs 0.04 and 0.12 nats.
- Latents are ranked by their share of the DoM difference, so a causal latent that DoM misses would
  not be found.
- The isotropic random directions are a weak null, since GPT-2's residual stream is anisotropic.

## Reproduce

Python 3.12. Runs on an 8 GB Apple Silicon laptop, one script at a time.

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                              # downloads GPT-2 small on first run
```

| step | command | writes |
|---|---|---|
| SAE check on synthetic data | `python -m scripts.synthetic_recovery` | `results/synthetic_recovery.json` |
| minimal pairs | `python -m scripts.build_data` | `results/dataset.json` |
| behaviour and layer sweep | `python -m scripts.behave` | `results/behave.json`, `results/layer_sweep.json` |
| DoM, probe, random directions | `python -m scripts.baselines` | `results/baselines.json` |
| train the SAEs | `python -m scripts.train_sae --site 4` (then `--site 9`) | `checkpoints/`, `results/sae_train_site*.json` |
| causal test of the latents | `python -m scripts.sae_effects` | `results/sae_effects.json` |
| latent profile | `python -m scripts.latent_profile` | `results/latent_profile.json` |
| figures | `python -m scripts.figures` | `figures/*.png` |

Every file in `results/` records the commit, config hash, library versions and device that made it.
Hyperparameters live in `config.yaml`. Trained SAEs are not in the repository.

## Layout

| path | contents |
|---|---|
| `data/` | templates, word lists, minimality checks |
| `behave/` | agreement metric and layer sweep |
| `patch/`, `causal/` | activation patching, ablation, effect tables |
| `baselines/` | DoM, linear probe, random directions |
| `sae/`, `collect/`, `selection/` | SAE model and training, activation streaming, latent ranking |
| `synthetic/` | superposition data with known features |
| `evaluate/` | tables, general-text loss, provenance |
| `scripts/` | one entry point per step |
