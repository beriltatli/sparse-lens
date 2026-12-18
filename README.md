# sparse-lens

Does a sparse autoencoder find the features GPT-2 small uses for subject-verb agreement, or only
features that correlate with it? This repo compares SAE latents with a difference-of-means (DoM)
direction and a linear probe, on the same sentences, with the same interventions and controls.

## Results

<!-- RESULTS -->

## Method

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

## Reproduce

Python 3.12. Runs on an 8 GB Apple Silicon laptop, one script at a time.

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
pytest -q                              # downloads GPT-2 small on first run
python -m scripts.synthetic_recovery
python -m scripts.build_data
python -m scripts.behave
python -m scripts.baselines
python -m scripts.train_sae --site 4
python -m scripts.train_sae --site 9
python -m scripts.sae_effects
python -m scripts.figures
```

Every file in `results/` records the commit, config hash, library versions and device that made it.
Hyperparameters live in `config.yaml`.
