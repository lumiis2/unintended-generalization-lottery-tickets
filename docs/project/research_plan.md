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

### 4. Localize base computation versus adapter computation — final mechanistic phase

**Completed evidence.** Broad base-column masking was valid but catastrophically
non-selective, and a direction-derived base-channel pilot failed to replicate.
Reversible LoRA gating provided the clearest localization result: SL depends
strongly on early LoRA updates, especially MLP layers 0--8, with layers 3--5
and `down_proj` as important subregions. A later targeted base screen produced
promising trait- and scope-specific candidates, but independently frozen
confirmation did **not** establish a robust shared sparse base-weight ticket.
The Taylor-contrastive MLP 6--8 candidate and the secondary owl Magnitude MLP
6--8 candidate therefore remain unconfirmed observations, not mechanisms.

**Current question.** The evidence shows selective causal structure in the
LoRA while leaving open whether those updates express SL locally or alter a
more distributed computation in the frozen base. The final phase consequently
moves from another broad static mask search to direct interventions on the
LoRA--base computation:

1. **A1 — effective LoRA swapping:** transfer fixed early WS updates into WC,
   and replace the corresponding WS updates with WC updates.
2. **A2 — effective LoRA interpolation:** move from WC to WS in weight space at
   frozen values of `alpha = 0, 0.25, 0.5, 0.75, 1` and test dose response.
3. **A3 — base-branch versus LoRA-branch patching:** run a small validated
   prefill pilot that separately patches `W0 x` and `DeltaW_LoRA x`; expand
   only if the technical and behavioural acceptance rule passes.
4. **A4 — preserve or reject the owl Magnitude candidate:** complete its
   frozen numeric, Wikitext, benchmark, response-validity, and later blinded
   coherence checks without retuning the mask.

A1--A4 are independent after one shared technical preflight and can run in
parallel. A later path-patching experiment and focused base x LoRA factorial
are explicitly conditional: they will run only if Phase A nominates a credible
base-mediated pathway without floor effects or generic capability damage. The
optional acquisition-versus-expression training experiment is not on the
critical path.

The frozen matrix, decision rules, dependency graph, commands, and artifact
paths are recorded in [Final mechanistic experiments
v1](../../experiments/subliminal_learning/final_mechanistic_v1/README.md).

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
