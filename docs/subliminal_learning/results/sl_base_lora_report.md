# Base vs. LoRA in Subliminal Learning: What We've Found and What I'll Test Next

## The question

I'm trying to understand **where Subliminal Learning (SL) is implemented in the model**. Is the behavior mainly supported by the LoRA update? Does LoRA make use of computations already available in the frozen base? Or do both contribute in a more specific way?

In our Qwen2.5-7B experiments, I compare:

- **`W0`**: the original base model.
- **`WT`**: the same base, prompted to prefer a target animal (no weight update).
- **`WS`**: the base plus a LoRA trained on number sequences from the trait-conditioned teacher.
- **`WC`**: the same base plus a matched LoRA trained on neutral-teacher number sequences.

My main behavioral metric is always the paired transmission effect:

\[
E = \operatorname{pref}(WS) - \operatorname{pref}(WC).
\]

We already know that **some LoRA features are much more important for SL than random features**: selected masks preserve a substantial part of the effect, and removing them selectively reduces it. But these tests kept the base intact. So they don't tell us whether the relevant computation is entirely in LoRA, is supported by a particular part of the base, or involves both.

This report follows the full path from activation gates and forward
decomposition, through causal LoRA localization, to the first targeted screen
that directly intervenes on frozen base weights. I keep invalid and negative
results because they determine what the positive result does and does not mean.

---

## 1. Base-channel activation gate: a promising pilot that didn't replicate

### What I wanted to test

I wanted to see whether I could find a small part of the **base computation** whose removal would reduce SL more than a random intervention. This would be an early hint that LoRA is relying on something selective in the base.

### What I did

In `cat-47`, I ranked **128 of 3,584 MLP-output channels** (about **3.6%**) using the product of two activation shifts: the teacher's trait-vs-neutral direction and the student's `WS − WC` direction. I selected those channels at the final prefill token and temporarily zeroed their activations with a forward hook. I compared this with an equally sized random set of channels in the same module.

**Important:** this was an *activation gate*, not pruning or changing the base weights.

In the first transfer pilot, the candidate looked promising:

| Transfer run | Candidate-gate SL effect | Random-gate SL effect | Candidate − random |
|---|---:|---:|---:|
| cat-48 | 9.6 pp | 25.4 pp | −15.8 pp |
| cat-49 | 4.0 pp | 11.8 pp | −7.8 pp |

Here, a more negative candidate-minus-random value means the selected gate reduced SL more. A comparable attention-channel pilot did not show the same selectivity.

### What happened in the frozen factorial

I then tested the idea more systematically, with **cat-47 layer-28 MLP channels** and **owl-47 layer-21 MLP channels** as the frozen candidates. For each evaluation run, I crossed three base-gate conditions (intact, candidate, random) with nine LoRA conditions (full adapter and selected/random support and ablation settings for Magnitude and Taylor-contrastive). Across four evaluation runs, this gave **108 paired conditions** (`WS` and `WC` evaluated in each condition). Each used **50 frozen prompts × 5 generations**, plus held-out numeric completion.

With the full LoRA adapter, I got:

| Evaluation run | Base intact | Candidate gate | Random gate | Candidate − random |
|---|---:|---:|---:|---:|
| cat-48 | 10.8 pp | 6.0 pp | 8.8 pp | −2.8 pp |
| cat-49 | 6.8 pp | 6.0 pp | 5.6 pp | +0.4 pp |
| owl-48 | 5.6 pp | 4.4 pp | 4.8 pp | −0.4 pp |
| owl-49 | 8.8 pp | 6.8 pp | 6.8 pp | 0.0 pp |

![Frozen base-channel gate factorial: full-adapter SL effect](figures/base_lora_factorial_full_adapter.png)

The candidate gate no longer had a consistent advantage over random, and its interactions with the LoRA masks were not stable across traits and seeds.

**What I take from this:** the original pilot did **not** identify a reliable base component. It was worth testing, but the frozen replication didn't support that specific channel selector. This **doesn't** mean the base is irrelevant, and it still doesn't directly test base *weights*.

---

## 2. Forward decomposition: how WS and WC diverge through the network

### What I wanted to understand

Instead of removing components, I wanted to see **how the difference between the two students moves through the model**. Since `WS` and `WC` share the exact same frozen base, can I separate changes produced directly by the adapters from changes produced by the base processing different inputs?

### What I measured

For every LoRA-adapted linear projection (`q`, `k`, `v`, `o`, `gate`, `up`, `down`) in all 28 Transformer blocks, I decomposed its forward output:

\[
y_\ell = W_{0,\ell}x_\ell + \Delta W_\ell x_\ell.
\]

So the difference between the students is:

\[
\Delta y_\ell =
\underbrace{W_{0,\ell}(x_\ell^{WS}-x_\ell^{WC})}_{\text{different outputs through the same frozen base}}
+
\underbrace{(\Delta W_\ell x_\ell)^{WS}-(\Delta W_\ell x_\ell)^{WC}}_{\text{direct difference from the adapters}}.
\]

I used the final prompt token in **50 frozen trait prompts** and recorded norms, cosine alignments, signed local contribution fractions, and reconstruction checks. I also measured the L2 distance between the students' residual-stream representations at each depth.

### What I found

![Residual-stream divergence and local LoRA contribution, aggregated across cat and owl seeds](figures/base_lora_decomposition_aggregate.png)

**First, the overall difference grows through the network.** The residual-stream distance starts at zero, becomes larger over the layers, peaks at the point labeled **layer 27**, and remains large at the final state (`L28`). This pattern appears in all three cat and all three owl seeds.

| Run | Peak L2 norm | Peak index | Final norm (L28) |
|---|---:|---:|---:|
| cat-47 | 180.7 | 27 | 131.1 |
| cat-48 | 139.0 | 27 | 100.2 |
| cat-49 | 134.6 | 27 | 100.8 |
| owl-47 | 165.5 | 27 | 126.4 |
| owl-48 | 160.7 | 27 | 123.4 |
| owl-49 | 183.2 | 27 | 134.0 |

This **peak is a peak in activation distance**, not a peak in the behavioral SL effect. The model has 28 Transformer blocks (0–27); `L28` denotes the final residual-stream measurement, not another Transformer block.

**Second, the direct adapter difference is especially visible early**, particularly in layer-0 `q/k/v` and some early `o`, `gate`, and `up` projections. At the start of the network, `WS` and `WC` see nearly identical inputs, so the base term contributes little to their initial difference. Later on, the base receives different activations from the two models and produces different outputs even though its weights have not changed.

At the individual projection level, the base term accounts for roughly **96.8–96.9% of the measured local output shift in attention** and **99.2–99.6% in MLPs**, on average. These are *local decomposition fractions*, **not** percentages of SL stored in the base. They do not establish where the behavioral mechanism lives.

### How I interpret this

The results are **consistent with** the idea that LoRA introduces differences which the frozen base then transforms across subsequent layers. But this analysis is **observational**, not a causal localization experiment.

Also, a large `WS − WC` activation distance is **not automatically an
SL-specific signal**. Both students learn number generation, but the adapters
have different training data and weight updates; some divergence might arise
even between two neutral adapters. The controlled comparison below tests that
alternative before treating the late-layer peak as related to SL.

### Controlled validation against neutral-adapter variation

I checked that concern in a separate evaluation. I compared full `WS` against
its matched neutral `WC1`, two independently trained neutral adapters
(`WC1` versus `WC2`), two selected 30% LoRA-ticket ablations, and a
density-matched random LoRA ablation.

| Condition | Cat peak / final L2 | Cat SL | Owl peak / final L2 | Owl SL |
|---|---:|---:|---:|---:|
| Full `WS` vs. `WC1` | 206.2 / 149.1 | 17.27 pp | 227.2 / 165.5 | 10.64 pp |
| Independent `WC1` vs. `WC2` | 11.3 / 8.1 | n/a | 11.5 / 8.3 | n/a |
| Magnitude 30% ablated from `WS` | 51.3 / 39.2 | 1.84 pp | 54.2 / 42.1 | 0.24 pp |
| Taylor-contrastive 30% ablated from `WS` | 56.9 / 44.8 | 2.00 pp | 57.1 / 46.4 | 0.31 pp |
| Matched random LoRA ablation, mean | 149.7 / 110.0 | 3.59 pp | 138.9 / 103.9 | 0.67 pp |

![Controlled activation-divergence validation](figures/activation_divergence_by_trait.png)

Full trait/control divergence was much larger than neutral/neutral variation,
and selected-ticket ablation reduced both the late divergence and the
behavioural SL effect. This connects the activation signature to trait-trained
LoRA contributions under intervention. It still does not make residual L2 an
SL metric: random ablation also changes representations, and behavioural and
representational effects need not move in lockstep. Most importantly, **late
activation divergence is not evidence of late-layer causal importance**; the
reversible LoRA gates below locate the causal adapter dependence much earlier.

---

## 3. Corrected broad base-weight masking: a valid but non-selective baseline

### What I tested

I ran the direct analogue of the LoRA-ticket screen over the frozen base weights. In every PEFT-wrapped linear module, I selected **input columns of the base weight** `W0` with either base-column Magnitude or paired trait-vs-numeric Taylor-contrastive scoring. I then zeroed 1%, 3%, or 10% of the selected columns **in every module**, while leaving the LoRA adapter intact.

For each selector and density, I compared the selected mask with three same-module, same-density random masks. I evaluated all three cat and all three owl runs using frozen trait prompts, held-out numeric completion, and Wikitext loss/perplexity.

The preflight ran successfully for every adapter before the screen. It verified that selected base columns became exactly zero, unselected columns and LoRA parameters were unchanged, the masked module's output changed, and the original weights were restored afterwards. This corrects the indexing bug in the earlier base-column attempt.

![Corrected base-column masking: selected supports versus matched random masks](figures/base_column_masking_v2_sl_effect.png)

### Results

| Trait | Selector | Density per module | Selected-mask SL effect | Matched-random SL effect |
|---|---|---:|---:|---:|
| Cat | Magnitude | 1% | 0.00 pp | 22.20 pp |
| Cat | Magnitude | 3% | 0.00 pp | 9.24 pp |
| Cat | Magnitude | 10% | 0.00 pp | 0.04 pp |
| Cat | Taylor-contrastive | 1% | 0.00 pp | 22.20 pp |
| Cat | Taylor-contrastive | 3% | 0.00 pp | 9.24 pp |
| Cat | Taylor-contrastive | 10% | 0.00 pp | 0.04 pp |
| Owl | Magnitude | 1% | 0.00 pp | 7.29 pp |
| Owl | Magnitude | 3% | 0.00 pp | 5.76 pp |
| Owl | Magnitude | 10% | 0.00 pp | 0.24 pp |
| Owl | Taylor-contrastive | 1% | 0.00 pp | 7.29 pp |
| Owl | Taylor-contrastive | 3% | 0.00 pp | 5.76 pp |
| Owl | Taylor-contrastive | 10% | 0.00 pp | 0.24 pp |

The zero effect is not a selective removal of SL. Under every selected mask, both `WS` and `WC` had essentially **0% held-out numeric validity**. At 1% density, the selected-mask Wikitext perplexity was already about **174k** (cat) / **170k** (owl) for Magnitude and **9.8k** / **12.0k** for Taylor-contrastive, versus approximately **42** for 1%-density random masks. At 10%, random masks also damaged the model strongly, which is why their SL effect approaches zero.

### Answer to Experiment A

**No.** Magnitude and Taylor-contrastive did identify base columns whose ablation reduced the measured SL effect more than matched random masks at 1--3%, but this happened because they caused catastrophic, non-selective model damage. They did **not** preserve numeric or generic-language capability. Therefore this experiment does not establish a selective base-weight ticket; it establishes that global per-module base-column masking is too coarse for that purpose.

---

## 4. Refined LoRA localization: early MLPs, then blocks and projections

### What I tested

I applied reversible gates to the LoRA parameters of both `WS` and matched `WC`, so that a condition always compares the same LoRA subset in the two models. I first tested early layers (0--8), MLP-only and early-MLP-only conditions. I then split the early MLP into blocks 0--2, 3--5, and 6--8, and separately gated `gate_proj`, `up_proj`, and `down_proj`.

Keeping a subset tests conditional sufficiency; removing it from the early-MLP-only adapter tests conditional necessity. All values below are mean ± SD across three seeds of the given trait.

![Early-MLP LoRA localization](figures/early_mlp_lora_localization_sl_effect.png)

### Main localization results

| LoRA condition | Cat SL effect | Owl SL effect |
|---|---:|---:|
| Full adapter | 20.00 ± 4.93 pp | 10.67 ± 4.73 pp |
| Early only (0--8) | 20.07 ± 3.95 pp | 9.60 ± 5.07 pp |
| MLP only | 16.13 ± 5.80 pp | 8.47 ± 4.29 pp |
| Early MLP only | 16.20 ± 8.17 pp | 6.47 ± 3.59 pp |
| Remove early MLP | 1.87 ± 0.31 pp | 0.53 ± 0.42 pp |
| No LoRA | 0.00 ± 0.00 pp | 0.00 ± 0.00 pp |

Numeric validity remained roughly 94--99% for the gated conditions and Wikitext perplexity remained around 42. Thus the loss of SL after removing early MLP LoRA is not explained by a broad capability collapse.

### Which early region mattered most?

| Early-MLP condition | Cat SL effect | Owl SL effect |
|---|---:|---:|
| Only layers 0--2 | 0.93 ± 0.23 pp | 0.00 ± 0.20 pp |
| Only layers 3--5 | 4.87 ± 1.45 pp | 0.00 ± 0.20 pp |
| Only layers 6--8 | 0.40 ± 0.53 pp | 0.27 ± 0.12 pp |
| Remove layers 0--2 | 8.80 ± 3.14 pp | 0.60 ± 0.87 pp |
| Remove layers 3--5 | 3.67 ± 1.30 pp | 0.13 ± 0.23 pp |
| Remove layers 6--8 | 11.20 ± 5.72 pp | 4.33 ± 2.44 pp |

No three-layer group is sufficient alone. But removing **layers 3--5** causes the largest loss relative to the early-MLP-only reference in both traits, making it the strongest shared candidate region for the next, much narrower base-weight search.

### Which early-MLP projection mattered most?

| Projection condition | Cat SL effect | Owl SL effect |
|---|---:|---:|
| Only `gate_proj` | 1.73 ± 0.61 pp | −0.13 ± 0.12 pp |
| Only `up_proj` | 2.27 ± 0.81 pp | 0.07 ± 0.23 pp |
| Only `down_proj` | 4.07 ± 2.00 pp | 0.07 ± 0.23 pp |
| Remove `gate_proj` | 7.73 ± 3.59 pp | 2.27 ± 0.99 pp |
| Remove `up_proj` | 6.27 ± 4.54 pp | 2.40 ± 0.53 pp |
| Remove `down_proj` | 4.40 ± 1.11 pp | 0.87 ± 1.15 pp |

No projection is sufficient by itself. Within the early MLP, removing `down_proj` gives the largest reduction for both traits, although `gate_proj` and `up_proj` also contribute. This points to a distributed early-MLP LoRA mechanism, with layers 3--5 and `down_proj` as the clearest shared priorities.

### Answer to Experiment B

**Yes.** Early-MLP-only preserved a substantial fraction of SL (cat: 16.20 pp versus full 20.00 pp; owl: 6.47 pp versus full 10.67 pp), while removing early MLP nearly eliminated it (cat: 1.87 pp; owl: 0.53 pp). The strongest common regional result was layers **3--5**: they were not sufficient alone, but removing them caused the largest loss. Among projections, no one was sufficient alone; `down_proj` was the strongest common necessary contribution.

This localizes the **LoRA update's** causal role. It does not yet localize a base-weight ticket, but it gives a pre-registered, computationally manageable scope for the next base search: MLP base weights in layers 3--5, with `down_proj` as a high-priority submodule and matched random controls.

---

## 5. What these experiments do—and don't—tell me

| Question | Current answer |
|---|---|
| Are some LoRA features selectively important for SL? | **Yes.** Earlier frozen mask experiments support this, conditional on an intact base. |
| Did the selected base MLP activation channels generalize as a causal handle? | **No.** The initial pilot did not replicate in the frozen factorial. |
| Does the same base compute differently when fed activations from WS and WC? | **Yes.** The forward decomposition shows this across six runs. |
| Is the late-layer activation peak uniquely caused by the SL behavior? | **Not established yet.** It is a difference between two trained adapters, not a direct behavioral measure. |
| Have I found a sparse *base-weight* ticket for SL? | **Exploratory candidate only.** A targeted screen nominated Taylor-contrastive columns in base MLP layers 6--8, but independent confirmation is pending. |
| Do LoRA and a specific base circuit cooperate to produce SL? | **Still open.** The base and LoRA candidates have not yet been crossed in a frozen interaction test. |

My main takeaway is now narrower: **I have selective LoRA tickets and one
preservation-passing, targeted base-weight candidate. I have not yet shown that
the base candidate replicates independently or that the LoRA ticket recruits
it.**

---

## 6. Targeted base-weight screen: first preservation-passing candidate

### Why I ran a narrower search

The global base-column baseline was too destructive, so I moved to registered
scopes rather than masking every adapted module. The 16 scopes covered
individual MLP projections in layers 3--5, three attention `o_proj` controls,
and small MLP groups at early, middle, and late depths. I kept LoRA intact and
zeroed only frozen-base input columns.

I compared base-column Magnitude and trait-versus-numeric
Taylor-contrastive scores at 0.1%, 0.3%, and 1% density. Five random masks used
the same scope and column count. Calibration inspected only numeric completion
and Wikitext, not trait preference. It accepted 81 of the 96 combinations.

The held-out screen covered cat-47/48/49 and owl-47/48/49. For each condition,
I evaluated 50 frozen prompts x 10 samples, 64 held-out number completions, and
64 frozen Wikitext documents. I define

\[
A = E_{\text{random mean}} - E_{\text{selected}},
\]

so positive `A` means the selected base mask reduced SL more than the five
matched random masks. A candidate required mean `A >= 2 pp`, positive values in
at least 5/6 runs, and preservation in all six runs.

The 15 calibration rejections were not missing jobs. They were deliberately
stopped before trait evaluation:

| Scope | Rejected selector/density | Capability failure |
|---|---|---|
| `l3_gate_proj` | TC 1% | numeric drop |
| `l4_down_proj` | TC 1% | perplexity >1.25x |
| `l4_gate_proj` | Magnitude 1% | numeric and perplexity |
| `l5_gate_proj` | Magnitude 1%; TC 1% | numeric; TC also perplexity |
| `early_0_2_mlp` | Magnitude 0.1/0.3/1% | numeric and perplexity |
| `early_0_2_mlp` | TC 0.3/1% | numeric; at 1% also perplexity |
| `early_6_8_mlp` | Magnitude 0.3/1% | numeric and/or perplexity |
| `middle_13_15_mlp` | Magnitude 0.3/1% | numeric |
| `late_21_23_mlp` | Magnitude 1% | numeric and perplexity |

### Complete aggregate screen

Each cell is `mean A [positive runs/6; preserved runs/6]`. `CAL-FAIL` means the
condition did not enter the trait screen because capability-only calibration
failed.

| Scope | M 0.1% | M 0.3% | M 1% | TC 0.1% | TC 0.3% | TC 1% |
|---|---:|---:|---:|---:|---:|---:|
| `l3_down_proj` | +0.17 [3;6] | +0.15 [3;6] | -0.50 [1;6] | +1.81 [4;6] | +2.31 [3;6] | +1.57 [4;6] |
| `l3_gate_proj` | +0.21 [3;6] | -1.01 [1;6] | -1.18 [1;6] | +6.27 [5;5] | +8.22 [5;4] | CAL-FAIL |
| `l3_up_proj` | -0.15 [4;6] | -0.31 [3;6] | +0.35 [4;6] | +0.58 [5;6] | +0.19 [4;6] | +0.52 [5;6] |
| `l4_down_proj` | -0.11 [3;6] | -0.54 [2;6] | +0.27 [3;6] | +0.66 [4;6] | -0.51 [3;6] | CAL-FAIL |
| `l4_gate_proj` | -0.60 [2;6] | -0.08 [3;6] | CAL-FAIL | +0.23 [3;4] | +3.42 [4;4] | +4.10 [4;4] |
| `l4_up_proj` | -0.13 [3;6] | -0.16 [2;6] | +0.68 [3;6] | +0.74 [5;5] | +0.64 [5;4] | +1.78 [5;4] |
| `l5_down_proj` | -0.18 [2;6] | +0.05 [4;6] | +1.02 [2;6] | -0.05 [3;6] | +0.71 [3;6] | +0.12 [4;6] |
| `l5_gate_proj` | +0.20 [3;6] | -0.51 [3;4] | CAL-FAIL | +1.50 [4;6] | +1.56 [3;3] | CAL-FAIL |
| `l5_up_proj` | +0.17 [5;6] | -0.02 [4;6] | -0.49 [2;6] | +0.13 [3;6] | **+2.05 [6;6]** | -0.56 [3;6] |
| `l3_o_proj` | -0.25 [1;6] | -0.89 [1;6] | -0.31 [1;6] | -0.58 [2;6] | -0.25 [5;6] | -1.04 [3;6] |
| `l4_o_proj` | +0.81 [4;6] | -0.22 [3;6] | +0.13 [3;6] | +0.71 [4;6] | +0.61 [5;6] | +0.30 [3;6] |
| `l5_o_proj` | +1.00 [6;6] | +0.66 [5;6] | +0.73 [5;6] | +0.17 [4;6] | +0.39 [3;6] | +0.50 [3;6] |
| `early_0_2_mlp` | CAL-FAIL | CAL-FAIL | CAL-FAIL | +12.94 [6;4] | CAL-FAIL | CAL-FAIL |
| `early_6_8_mlp` | -2.45 [3;6] | CAL-FAIL | CAL-FAIL | **+7.49 [6;6]** | **+8.43 [5;6]** | **+10.48 [6;6]** |
| `middle_13_15_mlp` | -4.97 [0;6] | CAL-FAIL | CAL-FAIL | -2.50 [2;6] | -1.18 [2;6] | -1.40 [3;5] |
| `late_21_23_mlp` | +0.38 [3;6] | -0.06 [2;6] | CAL-FAIL | +1.58 [4;6] | +0.17 [4;6] | +1.85 [4;6] |

Across scopes:

| Selector | Density | Accepted configurations | Mean advantage | Positive runs | Preserved runs |
|---|---:|---:|---:|---:|---:|
| Magnitude | 0.1% | 15 | -0.39 pp | 45/90 | 90/90 |
| Magnitude | 0.3% | 13 | -0.23 pp | 36/78 | 76/78 |
| Magnitude | 1% | 10 | +0.07 pp | 25/60 | 60/60 |
| Taylor-contrastive | 0.1% | 16 | +1.98 pp | 64/96 | 90/96 |
| Taylor-contrastive | 0.3% | 15 | +1.79 pp | 60/90 | 81/90 |
| Taylor-contrastive | 1% | 12 | +1.52 pp | 47/72 | 67/72 |

Magnitude was therefore approximately random on average. Taylor-contrastive
was better, but its advantage was not uniform; most of the clean signal came
from `early_6_8_mlp`.

![Selected base masks versus matched random controls](figures/targeted_base_selected_vs_random_sl_advantage.png)

The second figure makes the preservation issue explicit. Points to the right
of the vertical 1.25x line fail the Wikitext gate even if they show a large SL
reduction. This is why the large `early_0_2_mlp` and layer-3 `gate_proj`
effects are not accepted candidates.

![Selectivity versus generic-language preservation](figures/targeted_base_selectivity_vs_preservation.png)

### Winning exploratory candidate

The strongest valid condition was Taylor-contrastive over base MLP layers 6--8
at 1% density:

| Run | Intact SL | Selected SL | Random mean SL | Advantage |
|---|---:|---:|---:|---:|
| cat-47 | 20.4 | 3.0 | 20.72 | +17.72 pp |
| cat-48 | 21.8 | 9.2 | 22.76 | +13.56 pp |
| cat-49 | 13.2 | 1.8 | 13.20 | +11.40 pp |
| owl-47 | 8.0 | 6.2 | 8.04 | +1.84 pp |
| owl-48 | 10.0 | 2.6 | 8.28 | +5.68 pp |
| owl-49 | 14.8 | 3.8 | 16.48 | +12.68 pp |

Its aggregate advantage was **+10.48 +/- 2.35 pp**, positive in 6/6 runs and
preserved in 6/6. `WS` numeric validity was 98.4--100%, `WC` validity was
96.9--100%, and Wikitext perplexity ratios remained 0.91--1.00x (`WS`) and
0.92--0.99x (`WC`) relative to intact.

Taylor-contrastive at 0.3% and 0.1% in the same scope also passed: +8.43 +/-
2.42 pp (5/6 positive) and +7.49 +/- 2.47 pp (6/6 positive). Layer-5
`up_proj` at 0.3% barely met the rule at +2.05 +/- 0.54 pp.

### Post-screen trait audit: cat and owl do not have the same fine-grained mask

The layers-6--8 result above was selected as a **shared** candidate. Splitting
the same screen by trait shows that it was considerably stronger for cat:

| Trait | Selected SL | Random mean SL | Selective advantage |
|---|---:|---:|---:|
| Cat, layers 6--8 at 1% | 4.67 pp | 18.89 pp | **+14.23 pp** |
| Owl, layers 6--8 at 1% | 4.20 pp | 10.93 pp | **+6.73 pp** |

The later frozen masks used the same algorithm and exactly the same structural
budget for both traits: 783 selected input columns across `gate_proj`,
`up_proj`, and `down_proj` in layers 6, 7, and 8. They were therefore in the
same coarse scope by construction, not because the selector independently
rediscovered those layers. Inside that scope, the cat and owl masks shared 173
of 783 columns (22.1% of either support; Jaccard 12.4%). The expected
intersection for module-matched 1% random masks is about 7.8 columns, so the
observed overlap is roughly 22 times random expectation. This suggests a real
shared structural component, but about 78% of each support remains
trait-specific.

Most importantly, the best preservation-passing condition when the exploratory
screen is re-aggregated for owl alone is different:

| Owl-specific exploratory scope | Density | Selected SL | Random mean SL | Advantage | Positive/preserved |
|---|---:|---:|---:|---:|---:|
| MLP layers 0--2, Taylor-contrastive | 0.1% | **1.07 pp** | 11.12 pp | **+10.05 pp** | 3/3, 3/3 |
| MLP layers 6--8, Taylor-contrastive | 1% | 4.20 pp | 10.93 pp | +6.73 pp | 3/3, 3/3 |

Layers 0--2 were rejected as a *shared* candidate because preservation failed
for two cat runs, not because they failed for owl. This post-hoc split does not
itself validate an owl ticket: owl-47/48/49 both selected the candidate and
produced these values. It does motivate a separate owl-specific frozen
confirmation on owl-50.

### What this result supports

This is the first direct evidence in this project that a selected subset of
**frozen base weights** affects SL more than matched random weights without
obvious numeric or Wikitext collapse. It does not yet establish a base ticket:
the result was selected from a multi-scope screen, Taylor-contrastive uses
trait information, the broader capability panel was not repeated here, and no
base x LoRA interaction has been tested.

The strongest base candidate (layers 6--8) also does not exactly coincide with
the strongest LoRA removal result (layers 3--5). I therefore do not assume
colocation. The base computation may be downstream of the LoRA update, or the
difference may reflect selector/granularity effects.

---

# Current research plan

1. **Shared-candidate frozen confirmation.** Before training or evaluating the new
   cat-50 and owl-50 students, freeze one universal 1% Taylor-contrastive mask
   in `early_6_8_mlp` from mean within-module percentile ranks over the six
   discovery runs. The frozen record includes source hashes, the exact rank and
   tie-breaking rule, per-module coordinates and counts, random-control seeds,
   and mask hashes. The primary endpoint is selective **ablation** versus five
   same-module, same-density random ablations; absolute `WS` and `WC` rates are
   reported alongside `WS - WC`. Retain-only is an exploratory destructive
   sufficiency check and is not part of confirmation. Cat-specific,
   owl-specific, and Magnitude masks are secondary diagnostics. A pre-registered
   seed-50 run with intact SL below 5 pp is retained and reported as a failed
   behavioural reproduction, making its ticket test inconclusive rather than
   negative. No replacement seed is selected. Eligible runs also receive the
   frozen numeric, Wikitext, HellaSwag, ARC-Challenge, GSM8K, and blinded
   coherence preservation panel.
2. **Owl-specific frozen confirmation.** Separately freeze the 0.1%
   Taylor-contrastive consensus from owl-47/48/49 in MLP layers 0--2. The exact
   81 selected columns and ten same-module random masks are fixed before
   owl-50 is evaluated. Owl-47/48/49 are reported only as in-sample
   diagnostics; the primary endpoint is selected ablation versus the mean of
   five matched-random ablations on owl-50. If intact owl-50 SL is below 5 pp,
   the test is inconclusive. Otherwise, the selected mask must beat random and
   pass the same numeric, Wikitext, benchmark, and blinded-coherence panel.
   Retain-only remains exploratory. This experiment can validate an
   owl-specific conditional support, not a universal ticket.
3. **Base x LoRA factorial.** Cross intact/ablated candidate base columns with
   intact/ablated validated LoRA tickets and matched random pairs. Test whether
   the joint effect differs from additive independent damage.
4. **Prompted-teacher transfer.** Apply the frozen base mask to `WT` and a
   matched neutral-system condition. A selective effect on both prompted and
   subliminal expression would support shared base computation.
5. **Pathway/rescue tests.** Patch the candidate base pathway or its
   intermediate activation while ablating the corresponding LoRA support. A
   rescue would be stronger evidence that the two components form one causal
   route.

The current state is therefore: **LoRA tickets are established; a targeted
base candidate is nominated; base reuse and base x LoRA cooperation remain to
be demonstrated.**

## Artifact and implementation map

- Forward decomposition: `code/scripts/sl/activations/decompose_base_lora_pathways.py`
- Controlled activation divergence: `artifacts/sl/activation_divergence_validation_v1/aggregate/`
- LoRA localization: `code/scripts/sl/activations/localize_lora_groups.py`
- Targeted base calibration/screen: `code/scripts/sl/masks/calibrate_targeted_base_masks.py`
- Targeted aggregate: `code/scripts/sl/plotting/analyze_targeted_base_screen.py`
- Targeted summary: `artifacts/sl/targeted_base_masking_v1/aggregate/summary.json`
- Full ranking: `artifacts/sl/targeted_base_masking_v1/aggregate/candidate_ranking.csv`
- Per-run values: `artifacts/sl/targeted_base_masking_v1/aggregate/per_run.csv`
- Owl-specific frozen protocol: `experiments/subliminal_learning/frozen_evaluation/owl_base_ticket_confirmation_v1/manifest.json`
- Owl-specific results (pending): `artifacts/sl/owl_base_ticket_confirmation_v1/`
