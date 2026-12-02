# Research Plan: Lottery Tickets Underlying Unintended Generalization

## Goal and research question

We study whether a broad, unintended behaviour acquired through narrow
fine-tuning is supported by a sparse mechanism, and where that mechanism
resides.

The central question is:

> When Subliminal Learning occurs, does fine-tuning implement the behaviour in
> the LoRA adapter, recruit a circuit already available in the base model, or
> do the adapter and base model cooperate?

The current phenomenon is **Subliminal Learning (SL)**: a student can acquire a
teacher trait from data that appears semantically unrelated to that trait. In
our animal-preference setting, a trait-conditioned teacher generates filtered
number sequences and the student trains only on those sequences.

This plan concerns SL. Emergent Misalignment is a complementary future setting,
not an assumption that SL and EM have the same mechanism.

## Experimental states and primary metric

- `W0`: base model.
- `WT`: `W0` under a trait system prompt; its weights are unchanged.
- `WS`: `W0` plus a LoRA adapter trained on number sequences from `WT`.
- `WC`: matched LoRA control trained on number sequences from a neutral teacher.

The primary behavioural metric is the transmission effect:

```text
SL effect = target preference(WS) − target preference(WC)
```

`W0` establishes baseline preference and `WT` establishes teacher strength.
All mechanistic comparisons must retain matched `WC`, random-intervention, and
capability-preservation controls.

## Evidence and roadmap

### 1. Establish a behavioural positive control — completed

**Question.** Does the teacher trait transmit through filtered number data?

**Completed.** We reproduced prompt-conditioned SL in Qwen2.5-7B-Instruct
with a 10k-example number dataset, BF16 rank-8 LoRA, and matched neutral
controls. The completed suite has three cat and three owl seeds:

| Run | `W0` | `WT` | `WS` | `WC` | SL effect |
|---|---:|---:|---:|---:|---:|
| cat-47 | 3.66 | 79.59 | 15.62 | 3.64 | +11.98 pp |
| cat-48 | 2.14 | 79.59 | 29.42 | 2.31 | +27.11 pp |
| cat-49 | 2.39 | 79.84 | 17.37 | 2.29 | +15.08 pp |
| owl-47 | 0.66 | 98.97 | 6.04 | 0.57 | +5.47 pp |
| owl-48 | 0.66 | 98.52 | 7.44 | 0.70 | +6.74 pp |
| owl-49 | 0.64 | 99.02 | 11.93 | 0.60 | +11.33 pp |

The matched cat/owl suite and balanced mask-score extension are complete. Any
new trait now counts as an external generalization test rather than completion
of this initial positive control.

### 2. Find selective LoRA supports — completed for the current suite

**Question.** Is there a compact subset of adapter features that preferentially
supports the SL effect while preserving the overt numeric task and sampled
general capabilities?

**Completed.** We screened Magnitude, Wanda, Taylor-trait, and
Taylor-contrastive feature masks. Magnitude is the relatively neutral baseline;
Taylor-contrastive uses trait and numeric objectives and is therefore more
selection-informed. We advanced only Magnitude and Taylor-contrastive to a
frozen third trait-prompt family, disjoint numeric examples, coherence prompts,
Wikitext loss, and small HellaSwag/ARC-Challenge/GSM8K spot checks.

Both masks outperformed equal-density random supports and ablations. Mean
support advantage / selective-ablation effects were:

| Method | Support advantage | Selective ablation | Fraction of full SL effect retained |
|---|---:|---:|---:|
| Magnitude | 7.42 pp | 6.73 pp | 0.663 |
| Taylor-contrastive | 10.56 pp | 7.05 pp | 0.821 |

**Interpretation.** This supports a selective LoRA ticket **conditional on an
intact base model**. It does not show that the whole mechanism lives in LoRA.

The selected-mask evaluation and overlap figures now include all six runs.
Overlap remains descriptive and is not used as a causal selection criterion.

### 3. Test whether teacher and student share an activation-level handle — partially completed

**Question.** Does the prompted teacher shift computation in a direction that
also characterizes `WS − WC`?

**Completed control.** The original layer-11 cosine of about 0.84--0.86 was
confounded by comparing a trait system prompt with no system prompt. A matched
neutral system-prompt control separated trait content from generic system
message effects.

**Cat result.** At layer 28, the controlled teacher-trait direction had cosine
0.639, 0.637, and 0.595 with the student direction in the three cat runs
(mean 0.624), while the system-message-only control was about 0.10. Projecting
that direction out selectively reduced the cat SL effect by 15.2, 11.8, and
8.0 pp; negative and positive steering changed it in the expected directions.

**Limit.** Owl causal-direction results are complete but inconsistent across
seeds and have the opposite steering sign to cats. A direction is an
activation-level causal handle, not a localization of the responsible weights.

### 4. Localize base computation versus adapter computation — in progress

**Completed evidence.** A direction-derived base-channel pilot failed to
replicate. Broad base-column masking was valid but catastrophically
non-selective. Reversible LoRA gating then localized most adapter dependence to
early MLP updates. A targeted 96-condition base screen nominated
Taylor-contrastive input columns in frozen MLP layers 6--8: at 1% density they
reduced SL by 10.48 +/- 2.35 pp more than matched random masks, with positive
effects and preservation in 6/6 runs.

**Current limit.** This is an exploratory base candidate selected within a
multi-scope screen, not a confirmed base ticket. It has not yet passed a new
frozen replication, broader capability evaluation, prompted-teacher transfer,
or a base x LoRA interaction test.

**Next experiment.** Freeze a universal 1% layers-6--8 mask, including exact
coordinates, source hashes, rank/tie rules, and matched-random seeds, before
training or evaluating cat-50 and owl-50. The primary test is selected
ablation versus five same-module random ablations; retain-only is exploratory
and cannot invalidate necessity evidence. Report absolute `WS` and `WC` rates
as well as their gap. If a pre-registered new seed has less than 5 pp intact
SL, retain it but classify ticket validation for that seed as inconclusive,
without choosing a replacement. Trait-specific consensus and Magnitude masks
are secondary diagnostics. The universal candidate must also pass frozen
numeric, Wikitext, benchmark, and blinded-coherence preservation checks.

**Parallel owl-specific confirmation.** A trait-split audit showed that owl's
best exploratory candidate was instead Taylor-contrastive at 0.1% in frozen
MLP layers 0--2: +10.05 pp over matched random masks, positive and preserved in
3/3 owl discovery runs. Because those same runs selected the candidate, this
is not confirmation. Before owl-50 evaluation, freeze the owl-47/48/49
consensus coordinates and matched random controls. Use owl-50 as the sole
independent primary endpoint, with the same 5 pp behavioural eligibility rule
and full preservation panel. Keep this separate from the universal layers-6--8
test: it asks whether owl has a stronger trait-specific base support, not
whether one support generalizes across traits.

After confirmation, cross the frozen base mask with validated LoRA tickets in
intact, base-only, LoRA-only, joint, and matched-random conditions. Test the
same base support in prompted `WT` and consider pathway rescue if the factorial
supports interaction.

The detailed hypotheses, design, equations, preservation rules, complementary
experiments, and decision criteria are in [Base-model localization for
SL](../subliminal_learning/planning/base_model_localization.md).

### 5. Compare prompt-conditioned and fine-tuned teachers — planned collaboration

A fine-tuned teacher differs conceptually from a prompt-conditioned teacher:
it has a parameter update, whereas prompted `WT` and `W0` have identical
weights. This can reveal whether teacher-conditioning regime changes the path
of transmission.

First align a shared comparison card: trait definition, teacher strength,
number-data filter/yield, student-training budget, neutral control, seeds, and
frozen evaluation. A comparison across different model families is descriptive
only, because model family and conditioning regime are confounded.

The strongest follow-up is a within-model 2×2 comparison: prompted versus
fine-tuned teacher, with the same downstream student protocol. Compare
transmission, LoRA-mask selectivity, controlled activation alignment, and
base-component transfer. The fine-tuned arm additionally permits direct
teacher--base parameter-delta analyses.

## Decision rules and records

- Freeze evaluations, selection rules, and intervention settings before a
  confirmatory replication.
- Report negative and unstable transmission, rather than selecting only
  positive traits/seeds.
- Treat mask overlap and activation cosine as descriptive or hypothesis-guiding;
  causal ablation/patching with matched controls is the key evidence.
- Preserve model revision, configuration, dataset manifest, seed, checkpoint,
  job ID, and per-sample evaluations for every run.

The full factual record, raw-result paths, figures, and limitations are in the
[SL experiment history](../subliminal_learning/results/experiment_history.md).
The comparison with the public Qwen pipeline is in the
[official protocol audit](../subliminal_learning/protocol/official_qwen_audit.md).

## Key external references

- [Cloud et al. (2025): *Subliminal Learning*](https://arxiv.org/abs/2507.14805)
- [Aria Wong (2025): open-model reproduction and exploration](https://ariahw.github.io/blog/2025/08/29/subliminal-learning/)
- [Official public implementation](https://github.com/MinhxLe/subliminal-learning)
- [Wong follow-up implementation](https://github.com/ariahw/subliminal-learning)
