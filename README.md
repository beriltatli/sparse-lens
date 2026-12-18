# sparse-lens

Does a sparse autoencoder find the features GPT-2 small uses for subject-verb agreement, or only
features that correlate with it? This repo compares SAE latents with a difference-of-means (DoM)
direction and a linear probe, on the same sentences, with the same interventions and controls.

## Results

Numbers are means over the seven conditions where subject and final token differ (`simple` is
excluded) unless stated otherwise. Probe, DoM and SAE effects are measured on held-out subject nouns;
behaviour and the layer sweep fit nothing and use all sentences.

**GPT-2 small does the task.** is/are accuracy is 0.98 to 1.00 in all eight conditions, including
those with an opposite-number noun between subject and verb.

**The number signal moves from the subject to the final token.** Swapping the subject's residual
carries most of the effect up to site 4; the final token carries most of it from site 9.

![layer sweep](figures/layer_sweep.png)

**Decodable is not the same as used.** At the final token before block 7, the probe reads the
subject's number with 95.6% accuracy, but patching along its direction flips 1.9% of sentences
(random directions: 0.7%). Two blocks later, at 99.3% accuracy, it flips 59%. At the subject token the
probe stays at 100% at every site, while its flip rate falls from 96% at site 2 to under 1% at site 11.

![decode vs cause](figures/decode_vs_cause.png)

**SAE latents.** <!-- SAE -->

**The SAE code recovers known features.** On synthetic data with 256 features in 64 dimensions, the
top-k SAE finds 256/256. The L1 SAE finds 76 at coefficient 0.03 and 256 at 0.1, 0.3 and 1.0, though at
1.0 it leaves 52% of the variance unexplained. PCA and random dictionaries find none.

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
