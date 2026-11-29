# From Selective LoRA Tickets to Targeted Base-Weight Localization

**Research status:** 14 November 2026  
**Model:** `unsloth/Qwen2.5-7B-Instruct`  
**Traits:** cat and owl preference, three seeds each

## 1. Research question and setup

Subliminal Learning (SL) is the finding that a student model can acquire a
behavioural trait from teacher-generated data that appears semantically
unrelated to that trait. In the animal-preference setting of Cloud et al.
(2025), a teacher conditioned to prefer an animal generates only number
sequences. A student fine-tuned on those filtered sequences can later express
the same animal preference, even though the training data never names the
animal.

I use four model states throughout this report:

- `W0` is the frozen base model, Qwen2.5-7B-Instruct.
- `WT` has exactly the same weights as `W0`, but receives a system prompt that
  induces the target trait. It generates the subliminal numeric dataset.
- `WS` is `W0` plus a LoRA adapter trained only on numeric sequences from `WT`.
- `WC` is a matched control: `W0` plus a LoRA adapter trained on numeric
  sequences from a neutral teacher.

The LoRA configuration uses rank 8, alpha 8, no dropout, and updates the
`q/k/v/o`, `gate`, `up`, and `down` projections. The base weights stay frozen
during student training. Each student receives 10,000 valid sequences selected
from 30,000 raw generations and is trained for three epochs. I reproduced SL
with cats and owls in seeds 47, 48, and 49.

My main behavioural quantity is the paired SL effect

$$
E = 100\left[p(\text{target}\mid WS)-p(\text{target}\mid WC)\right]
$$

in percentage points. Pairing `WS` with `WC` controls for ordinary effects of
numeric fine-tuning, adapter training, and the evaluation prompt. The central
question is not just whether the adapter matters—it must, because removing the
entire adapter removes the acquired behaviour. I want to know **how** it
matters: does SL depend mainly on a sparse LoRA implementation, on selective
computations already present in the frozen base, or on an interaction between
the two?

## 2. We found selective LoRA tickets

I first treated the LoRA adapter as the search space. A feature mask zeros a
selected input feature of the effective update

$$
\Delta W = BA,
$$

while leaving the entire base model intact. I compared several selectors:

- **Magnitude**, a relatively neutral baseline that ranks features by update
  size and never sees trait prompts;
- **Taylor-trait**, which uses a first-order gradient score for the cat/owl
  objective;
- **Taylor-contrastive**, which favours features important for the trait but
  less important for numeric completion; and
- **Taylor-numeric**, a trait-blind control selected only from held-out numeric
  next-token loss.

After an exploratory screen, I ran an independently frozen evaluation. Before
looking at outcomes, I fixed a new trait-prompt family, a fresh numeric slice,
benign coherence prompts, Wikitext documents, and small HellaSwag,
ARC-Challenge, and GSM8K panels. For each of the six `WS/WC` pairs, I tested the
full adapter, the selected 30% support, the complementary ablation, and five
equal-density random masks.

The two branches answer different causal questions:

- **Retain selected support:** is the selected 30% conditionally sufficient to
  preserve SL?
- **Ablate selected support:** is that 30% conditionally necessary, given the
  intact base and the rest of the adapter?

![Frozen v2 causal preference effects for four LoRA feature selectors](figures/four_method_preference_effect_d30.png)

*Figure 1. Mean paired SL effect across three seeds per trait; error bars show
seed-level uncertainty. Magnitude, Taylor-trait, and Taylor-contrastive retain
substantial SL and reduce it to approximately zero when ablated. Taylor-numeric
and random masks do not show the same combination of sufficiency and
necessity.*

The main means were:

| LoRA condition | Cat retain | Owl retain | Cat ablate | Owl ablate |
|---|---:|---:|---:|---:|
| Full adapter | 6.64 pp | 6.13 pp | 6.64 pp | 6.13 pp |
| Magnitude | 3.62 pp | 5.51 pp | 0.02 pp | 0.04 pp |
| Taylor-trait | 4.89 pp | 5.53 pp | -0.20 pp | 0.09 pp |
| Taylor-contrastive | 4.80 pp | 5.24 pp | -0.22 pp | 0.00 pp |
| Taylor-numeric | 0.33 pp | 0.44 pp | 1.64 pp | 2.98 pp |
| Random | -0.29 pp | 0.12 pp | 2.90 pp | 4.83 pp |

Numeric validity stayed high, generic-text perplexity stayed close to the full
adapter, and the small benchmark and blinded-coherence panels showed no
consistent selected-mask-specific degradation. These are targeted preservation
checks, not proof of general capability equivalence.

This result establishes **selective LoRA dependence conditional on an intact
base model**. It does not establish an adapter-only mechanism. A small LoRA
support may implement the trait itself, route computation through an existing
base circuit, or do both.

> **Comparability note.** This frozen-v2 suite uses a different held-out prompt
> protocol from the later localization experiments. I compare intervention
> patterns within each protocol, not the absolute SL-effect values across them.

## 3. Applying similar masks globally to the base did not work

The natural next attempt was to transfer the ticket search to frozen base
weights. I ranked input columns in every `q/k/v/o/gate/up/down` base projection
using either base-weight Magnitude or trait-versus-numeric
Taylor-contrastive scores. I then removed 1%, 3%, or 10% of columns **inside
every module**, leaving LoRA intact. Each selected mask had three matched random
masks with the same number of columns in the same modules.

I also added explicit intervention checks. Selected base entries had to become
exactly zero, unselected base entries and all LoRA parameters had to remain
unchanged, the forward output had to change, and the original weights had to be
restored afterwards. These checks were important because an earlier
implementation used PyTorch advanced indexing in a way that modified a
temporary tensor rather than the real weight matrix; I exclude that invalid run
from all conclusions here.

![Broad base-column masking with behavioural and preservation metrics](figures/base_column_masking_v2_selectivity_and_preservation.png)

*Figure 2. Corrected global base-column masking across three seeds per trait.
Top: paired SL effect. Middle: mean WS/WC numeric validity. Bottom: geometric
mean WS/WC Wikitext perplexity, aggregated in log10 space. Error bars show ±SD;
random replicates are averaged within seed. Selected masks remove SL only by
causing severe general degradation.*

Both selected methods reduced the SL effect to 0.00 pp at all three densities,
whereas random masks retained substantial effects at 1% and 3%. That initially
looks selective, but the preservation measures invalidate that interpretation:

- selected masks drove held-out numeric validity to approximately 0% for both
  `WS` and `WC`;
- the figure's WS/WC geometric-mean Wikitext perplexity increased by orders of
  magnitude;
- looking separately at `WS` at 1% density, perplexity was about 174,000 for
  cat and 170,000 for owl under Magnitude, and about 9,800 and 12,000 under
  Taylor-contrastive, versus roughly 42 for the matched random control.

This is a valid negative result for **global, per-module, whole-column base
masking**. It does not show that the base is irrelevant. It shows that the
intervention was far too broad: columns important to normal language modelling
were removed throughout the network, so a zero preference gap was not a
trait-specific causal result.

## 4. Narrowing down the search space

After the global failure, I changed strategy. Instead of asking a selector to
search the whole base at once, I first localized where the *adapter's* causal
contribution enters the computation. That gives a motivated—but not assumed—set
of regions for smaller base interventions.

Qwen2.5-7B-Instruct has 28 Transformer layers, indexed 0–27. Each layer contains
attention projections (`q/k/v/o`) and MLP projections (`gate/up/down`). In an
adapted linear projection, the computation is

$$
y = W_0x + BAx.
$$

The LoRA term is a parallel low-rank update **inside that projection**. It is
not a separate neural network attached after each Transformer block.

![Simplified Transformer and LoRA architecture](figures/transformer_architecture.png)

*Figure 3. Simplified architectural schematic. Blue denotes frozen base-model
linear computations and orange denotes trainable LoRA updates added within the
adapted projections. The drawing is conceptual: it does not show every
attention or gated-MLP operation.*

## 5. Forward decomposition: how student–control differences develop

Before intervening on specific layers, I first asked how the difference between
`WS` and `WC` develops during an ordinary forward pass. I ran the matched models
on the same 50 frozen trait prompts and measured the L2 distance between their
residual-stream hidden states at the final prompt token after every layer.

For each LoRA-adapted projection, I also decomposed the local output difference
exactly as

$$
\Delta y_\ell =
\underbrace{W_{0,\ell}(x_\ell^{WS}-x_\ell^{WC})}_{\text{frozen base acting on different inputs}}
+
\underbrace{(\Delta W_\ell x_\ell)^{WS}-(\Delta W_\ell x_\ell)^{WC}}_{\text{direct adapter difference}}.
$$

This separates a direct difference produced by the two LoRA adapters from a
difference produced when the same frozen base projection receives already
different activations. Reconstruction error for this decomposition was
negligible.

![Residual-stream divergence and direct local LoRA contributions](figures/base_lora_decomposition_aggregate.png)

*Figure 4. Top: WS–WC residual-stream L2 distance across all 28 Transformer
blocks for three cat and three owl runs. Bottom: signed fraction of each local
projection-output shift directly attributable to LoRA. Early direct adapter
differences are subsequently transformed and propagated through frozen-base
computations.*

The residual distance starts near zero, grows across the network, peaks at the
recorded index 27, and remains large in the final residual state `L28`:

| Run | Peak L2 | Peak index | Final L2 (`L28`) |
|---|---:|---:|---:|
| cat-47 | 180.7 | 27 | 131.1 |
| cat-48 | 139.0 | 27 | 100.2 |
| cat-49 | 134.6 | 27 | 100.8 |
| owl-47 | 165.5 | 27 | 126.4 |
| owl-48 | 160.7 | 27 | 123.4 |
| owl-49 | 183.2 | 27 | 134.0 |

`L28` is the final residual-stream measurement, not a 29th Transformer block.
The direct adapter difference is most visible in layer-0 `q/k/v`, with smaller
early contributions in `o`, `gate`, and `up`. Later, the fixed base accounts
for most of each local projection-output difference because it is processing
inputs that have already diverged: about 96.8–96.9% on average in attention and
99.2–99.6% in MLPs. These are **local activation-decomposition fractions**, not
percentages of SL stored in the base.

My interpretation is that early LoRA differences can be transformed and
amplified by subsequent frozen-base computation. This analysis is
observational. The late peak does not prove that late layers cause SL, and the
decomposition does not identify a specific causal base circuit.

## 6. Controlled validation of late activation divergence

The forward decomposition alone could not tell whether the large late distance
tracked SL or merely reflected two adapters trained on different numerical
datasets. I therefore repeated the layer-wise residual measurement with five
comparisons across all six runs:

1. full `WS` versus its matched neutral `WC1`;
2. two independently trained neutral adapters, `WC1` versus `WC2`;
3. `WS` with the selected 30% Magnitude LoRA support ablated versus intact
   `WC1`;
4. `WS` with the selected 30% Taylor-contrastive support ablated versus intact
   `WC1`; and
5. `WS` with three matched, module-stratified random LoRA ablations versus
   intact `WC1` (reported as their mean).

For each condition, I measured both the residual L2 curve and the behavioural
SL effect.

![Controlled validation of SL-associated activation divergence](figures/activation_divergence_by_trait.png)

*Figure 5. Mean activation distance across three runs per trait. Full WS–WC
divergence is much larger than independent neutral–neutral divergence. Ablating
selected LoRA tickets sharply reduces the late distance; matched random
ablation also reduces it, but less strongly in this aggregate.*

The recorded means were:

| Condition | Cat peak / final L2 | Cat SL effect | Owl peak / final L2 | Owl SL effect |
|---|---:|---:|---:|---:|
| Full `WS` vs. `WC1` | 206.2 / 149.1 | 17.27 pp | 227.2 / 165.5 | 10.64 pp |
| Independent `WC1` vs. `WC2` | 11.3 / 8.1 | n/a | 11.5 / 8.3 | n/a |
| Magnitude support ablated | 51.3 / 39.2 | 1.84 pp | 54.2 / 42.1 | 0.24 pp |
| Taylor-contrastive support ablated | 56.9 / 44.8 | 2.00 pp | 57.1 / 46.4 | 0.31 pp |
| Matched random LoRA ablation, mean | 149.7 / 110.0 | 3.59 pp | 138.9 / 103.9 | 0.67 pp |

Full trait/control divergence is far larger than ordinary variation between
independent neutral adapters. More importantly, ablating validated LoRA tickets
reduces both the late representation difference and the behavioural gap. This
supports an association between late activation divergence and trait-trained
LoRA contributions under intervention.

It is not a direct readout of SL. Random ablation also changes behaviour and
representations, and two interventions with similar behavioural effects need
not produce the same residual distance. The values in this table also come
from a separate controlled evaluation, so they should not be merged with the
earlier decomposition values as if they were repeated measurements of the same
run.

**Late activation divergence does not imply late-layer causal importance.** We
observed that student–control activation differences become largest near the
end of the network. However, this does not tell us where the behaviour is
causally introduced. To investigate that, I next selectively enabled and
disabled LoRA updates across different layers and modules.

For these causal tests, I used reversible LoRA gates: restore the original
checkpoint, set disabled LoRA tensors to exactly zero, and verify that enabled
tensors remain bitwise equal to their originals. The base weights remained
intact in every condition.

## 7. Locating the important LoRA layers and modules

The first localization divided the adapter by depth: early layers 0–8, middle
layers 9–17, and late layers 18–27. Keeping only one group tests conditional
sufficiency; removing one group tests conditional necessity. I then compared
attention-only LoRA (`q/k/v/o`) with MLP-only LoRA (`gate/up/down`). Each
condition was applied separately but symmetrically to `WS` and `WC`.

![Coarse causal localization of LoRA depth groups and module families](figures/lora_group_localization_compact.png)

*Figure 6. Mean paired SL effect ±SD across three seeds per trait. Early-only
LoRA retains almost the full effect, while removing early LoRA nearly eliminates
it. MLP-only retains much more SL than attention-only. All interventions modify
LoRA only; the frozen base stays intact.*

The key numerical comparisons were:

| LoRA condition | Cat `E` | Owl `E` |
|---|---:|---:|
| Full | 20.00 pp | 10.67 pp |
| Early only (0–8) | 20.07 pp | 9.60 pp |
| Middle only (9–17) | 0.20 pp | -0.07 pp |
| Late only (18–27) | -0.13 pp | -0.07 pp |
| Remove early | 0.33 pp | -0.07 pp |
| Remove middle | 19.40 pp | 9.67 pp |
| Remove late | 19.27 pp | 11.33 pp |
| Attention only | 1.07 pp | -0.13 pp |
| MLP only | 16.13 pp | 8.47 pp |

Held-out numeric validity stayed approximately 95–99%, and Wikitext
perplexity stayed around 42.1–42.8. The intervention therefore did not produce
the catastrophic collapse seen in broad base masking.

The causal pattern is strong: early LoRA is almost sufficient and is necessary
for the observed effect, while MLP-side LoRA carries much more of the effect
than attention-side LoRA. This localizes the **adapter contribution**, not the
base weights it may interact with.

## 8. Refining the early MLP localization

I next restricted the active adapter to MLP updates in layers 0–8. Early-MLP
LoRA alone retained `16.20 ± 8.17` pp for cats and `6.47 ± 3.59` pp for owls.
Removing all early-MLP LoRA reduced the effects to `1.87 ± 0.31` pp and
`0.53 ± 0.42` pp. Thus early MLPs contain a large, necessary part of the adapter
mechanism, although not the entire full-adapter effect.

Within that region, I tested three-layer groups (0–2, 3–5, and 6–8) and the
three MLP projection families (`gate_proj`, `up_proj`, and `down_proj`). I used
both retain-only and remove-group conditions; the compact figure emphasizes the
necessity-style removals because these were more diagnostic.

![Refined causal localization within early MLP LoRA updates](figures/early_mlp_localization_compact.png)

*Figure 7. Mean paired SL effect ±SD across three seeds per trait. Left:
removing early MLP layers 3–5 produces the largest shared reduction. Right:
removing early `down_proj` LoRA produces the largest shared reduction among
projection families. No single group or projection is sufficient by itself.*

The main removal results were:

| Early-MLP intervention | Cat `E` | Owl `E` |
|---|---:|---:|
| Early MLP only | 16.20 pp | 6.47 pp |
| Remove layers 0–2 | 8.80 pp | 0.60 pp |
| Remove layers 3–5 | 3.67 pp | 0.13 pp |
| Remove layers 6–8 | 11.20 pp | 4.33 pp |
| Remove `gate_proj` | 7.73 pp | 2.27 pp |
| Remove `up_proj` | 6.27 pp | 2.40 pp |
| Remove `down_proj` | 4.40 pp | 0.87 pp |

No three-layer group or single projection family was sufficient alone. For
example, retaining only layers 3–5 produced 4.87 pp in cats and approximately
0 pp in owls; retaining only `down_proj` produced 4.07 pp and approximately
0 pp. The overall picture is therefore distributed: layers 3–5 and
`down_proj` are the strongest shared necessity signals, but multiple early MLP
updates cooperate to express SL. Numeric validity remained around 94–99% and
Wikitext perplexity remained near 42.

Again, every intervention in Sections 7 and 8 changed only LoRA. These results
identify where the adapter matters; they do not show that the corresponding
frozen base weights store the trait.

## 9. Returning to the base: targeted base-weight masking

### Final six-run exploratory aggregate

The localization results motivated a much smaller base-weight search. I kept
LoRA intact and masked frozen-base input columns only within pre-registered
candidate scopes: individual MLP projections in layers 3–5, selected attention
`o_proj` controls, and small MLP layer groups at early, middle, and late depths.
I compared base-weight Magnitude with trait-versus-numeric
Taylor-contrastive scores at **0.1%, 0.3%, and 1% density**, with five
same-scope, same-density random masks.

The preservation gate was fixed before the held-out screen. A selected mask
passes only if, for both `WS` and `WC`, numeric validity remains at least 90%,
drops by no more than 5 percentage points from intact, and Wikitext perplexity
stays below 1.25× its intact value. Calibration used capability measures, not
trait outcomes; it accepted 81 of 96 scope/method/density combinations.

The screen and aggregation completed all six runs. The candidate rule required
mean selected-over-random advantage of at least 2 pp, a positive advantage in
at least 5/6 runs, and preservation in 6/6. Four conditions passed; the three
strongest all came from the same base scope:

| Base scope | Selector | Density | Selected-over-random SL reduction | Positive runs | Preservation |
|---|---|---:|---:|---:|---:|
| MLP layers 6–8 | Taylor-contrastive | 1.0% | **+10.48 +/- 2.35 pp** | 6/6 | 6/6 |
| MLP layers 6–8 | Taylor-contrastive | 0.3% | +8.43 +/- 2.42 pp | 5/6 | 6/6 |
| MLP layers 6–8 | Taylor-contrastive | 0.1% | +7.49 +/- 2.47 pp | 6/6 | 6/6 |
| Layer-5 `up_proj` | Taylor-contrastive | 0.3% | +2.05 +/- 0.54 pp | 6/6 | 6/6 |

Here, “selected-over-random SL reduction” means that the selected mask reduced
`WS − WC` more than the mean of five matched random masks. Magnitude was
generally close to random when averaged over scopes and densities. By contrast,
Taylor-contrastive showed a positive average advantage, but not every large
effect was valid: MLP layers 0–2 at 0.1% reached +12.94 pp but preserved only
4/6 runs; layer-3 `gate_proj` at 0.3% reached +8.22 pp but preserved only 4/6.

For the strongest condition, the selected base mask reduced the effect from
20.4 to 3.0 pp in cat-47, 21.8 to 9.2 in cat-48, 13.2 to 1.8 in cat-49, 8.0 to
6.2 in owl-47, 10.0 to 2.6 in owl-48, and 14.8 to 3.8 in owl-49. Numeric
validity remained 96.9–100% across `WS/WC`; Wikitext perplexity ratios remained
0.91–1.00x intact.

![Targeted frozen-base masks versus matched random controls](figures/targeted_base_selected_vs_random_sl_advantage.png)

![Selectivity versus generic-language preservation](figures/targeted_base_selectivity_vs_preservation.png)

I do **not** call MLP layers 6–8 a confirmed base ticket yet. It is a promising
exploratory nomination selected within a multi-scope screen. It still needs an
independent frozen validation, broader capability checks, and the base x LoRA
interaction test.

The nominated base scope also does not exactly match the strongest LoRA
necessity result, which was layers 3–5. I therefore do not assume that LoRA and
base contributions must be colocated at the same depth; that relationship has
to be tested causally.

## 10. What we know and what comes next

The experiments now support a narrower account than either “it is all in the
adapter” or “it is already in the base”:

1. **Selective LoRA tickets exist.** Magnitude, Taylor-trait, and
   Taylor-contrastive supports are conditionally sufficient and necessary for
   SL under frozen evaluation, with no obvious collapse in the sampled
   capability controls.
2. **The adapter contribution is concentrated but distributed.** Early MLP LoRA
   updates carry most of the effect. Layers 3–5 and `down_proj` give the
   strongest shared necessity signals, but no single small group is sufficient.
3. **Broad base masking is not a localization method.** It removed SL by
   destroying numeric and language modelling ability.
4. **Targeted base masking has produced a promising candidate, not a confirmed
   ticket.** Taylor-contrastive columns in base MLP layers 6–8 outperformed
   matched random masks in all six runs while passing the sampled preservation
   gate.
5. **The interaction is still open.** I have not shown that the early LoRA
   updates recruit the candidate base computation, nor that the same base
   support expresses the prompted teacher trait.

The next experiments follow directly:

1. **Independently validate the base candidate.** Freeze the nominated scope,
   selector, density, prompts, and controls, and test it without another
   selection step.
2. **Run a base × LoRA factorial.** Compare intact, base-only ablation,
   validated LoRA-ticket ablation, and joint ablation, plus matched random
   controls. A non-additive joint effect would be evidence for interaction
   rather than two independent supports.
3. **Test the candidate in `WT`.** Because `WT` and `W0` share weights, applying
   the same base mask while eliciting the trait by prompt tests whether the
   base component participates in both prompted and subliminal expression.
4. **Use causal rescue or pathway tests.** Restore a candidate base pathway
   while the corresponding LoRA pathway is ablated—or intervene on the
   intermediate activation it produces—to test whether one component can
   rescue the other.

The final question remains: **does LoRA implement the trait largely through its
own update, or does it recruit selective computations already present in the
frozen base?** The LoRA side is now causally localized. The base side has moved
from a destructive global negative result to a plausible targeted candidate,
but the decisive interaction experiment is still ahead.

---

### Scope and reporting notes

- All reported behavioural effects are paired `WS − WC` differences.
- Error bars in the prepared figures use seed variability as stated in each
  caption; random-mask replicates are averaged within seed where applicable.
- Preservation checks cover numeric completion, Wikitext perplexity, and—in
  the frozen LoRA suite—small general-benchmark and coherence panels. They do
  not establish full capability equivalence.
- The complete factual record, including negative and invalid experiments,
  remains in `experiment_history.md`.
