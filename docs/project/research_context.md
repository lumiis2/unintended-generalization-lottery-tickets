# Project context: lottery tickets and unintended generalization

Last updated: 2026-11-20. This is a living record, not a frozen protocol. Claims are
tagged as **[Literature]**, **[User hypothesis]**, **[Prior local work]**, or
**[Assistant suggestion]** so that evidence and proposals do not get conflated.

## Objective and research questions

Study whether broad unintended behaviors induced by narrow finetuning are carried
by sparse subnetworks, and where those mechanisms reside:

1. Does a compact, causally sufficient and selective subnetwork exist?
2. Does it pre-exist in the base model, live in the finetuning update/adapter, or
   depend on their interaction?
3. Do prompted teachers and subliminally trained students reuse the same substrate,
   or implement behaviorally similar traits through distinct mechanisms?

Candidate phenomena are emergent misalignment (EM), subliminal learning (SL), and
inductive backdoors. Initial new work is focused on SL; substantial EM experiments
already exist locally.

## Repository documentation policy

- **[Project convention]** Keep the repository DRY, concise, and easy to
  navigate. The root `README.md` is the short landing page;
  `docs/project/research_plan.md` is the detailed plan and current roadmap; and
  `docs/subliminal_learning/results/experiment_history.md` is the factual
  record of completed SL work.
- **[Project convention]** `sl_base_lora_report.md` is the focused technical
  report for the current localization phase, while `research_report.md` is the
  shorter presentation narrative. Historical `_v1`, `_vf`, translated, and
  PDF files are snapshots; they must not supersede the canonical Markdown
  record above.
- **[Project convention]** Do not create a README for every directory, duplicate
  a result across Markdown files, or create a new Markdown document by default.
  First check whether the information belongs in one of the canonical documents
  above. Create a separate document only for a distinct durable purpose, such
  as an exact protocol audit or an independently scoped colleague experiment.
- **[Project convention]** Before creating any new project Markdown document,
  explicitly consult the user about why an existing canonical document is not
  sufficient.

## Terminology

- **Unintended generalization:** narrow finetuning induces broad behavior not
  explicitly represented by the nominal training task.
- **SL:** a student trained on teacher-generated data acquires a teacher trait even
  when the data is semantically unrelated to that trait and filtered accordingly.
- **Lottery ticket / sparse substrate:** a sparse set of parameters or structured
  units that is causally relevant to a behavior. Sufficiency, necessity,
  selectivity, trainability after rewinding, and transfer are distinct claims.
- **W0:** shared base/reference model.
- **WT:** trait-expressing teacher. In the proposed SL setup, WT has W0's weights
  and is trait-conditioned only by a prompt; thus WT = W0 in weights, but not as a
  complete inference condition.
- **WS:** student initialized from W0 and finetuned on unrelated outputs from WT.
- **WC:** control student initialized from W0 and trained identically on outputs
  from a neutral/unconditioned teacher.
- **ST / SS:** candidate causal parameter sets attributed using teacher-condition
  and student contrasts, respectively. Their exact parameter domain and attribution
  algorithm are not yet defined.

## Established evidence

### Literature and public implementations

- **[Literature: Cloud et al. 2025, arXiv:2507.14805]** Teachers created by either
  prompting or finetuning transmit animal/tree preferences and misalignment through
  filtered number sequences; traits also transmit through code and reasoning traces.
  The main prompted preference setup uses GPT-4.1 nano, 30k generations filtered and
  subsampled to 10k, 10 student epochs, a neutral-teacher dataset control, three
  seeds, and preference evaluations over prompt variants. Transmission is unreliable
  across different model initializations. The paper proves a local/small-step result:
  with shared initialization, student updates on teacher outputs move toward the
  teacher update unless the relevant directions are orthogonal. This does not by
  itself localize a sparse LLM mechanism.
- **[Literature: Frankle & Carbin 2018; Renda et al. 2020]** Lottery-ticket work
  motivates testing sparse trainable subnetworks and comparing rewinding/fine-tuning;
  existence of such tickets for SL is not established by those papers.
- **[Public follow-up: Aria Wong 2025]** Gemma 2 experiments use finetuned LoRA
  teachers rather than the proposed prompt-only teacher. Detailed results report no
  meaningful SL for Gemma-2-2B and meaningful but animal-dependent SL for Gemma-2-9B.
  The post's introductory summary reverses those sizes once; treat the detailed
  sections as authoritative unless verified otherwise. It reports: subliminal vs
  control activations are linearly classifiable; SAE feature activation and
  reconstruction-error differences exist; and subliminal-number steering directions
  are weak and have low cosine similarity to direct animal-preference directions.
  Hence this source does **not** establish a shared canonical activation direction.
  Its public repository provides Gemma/Unsloth pipelines for finetuning, evaluation,
  SAE caching, probes, steering, and toy superposition models.

### Prior local EM work (reported artifacts; not independently reproduced here)

- **[Prior local work]** `code/legacy/emergent_misalignment/EM_Project_Overall_Record.docx` and
  Suites I/J/K/L use Qwen2.5-14B-Instruct with rank-32 rsLoRA for medical, financial,
  sports, and benign control organisms.
- Reported findings: structured group-sparse tickets retain EM to about 80%
  sparsity and can recover EM after rewind/retraining; magnitude masks largely track
  a base-model magnitude prior and do not transfer across organisms; Taylor masks
  show a smaller EM-specific overlap signal and recruit mid-layer attention channels.
  A causal bridge from those Taylor channels to the previously observed shared
  activation direction remains untested.

#### Audit of the local EM artifacts

- **[Prior local work]** The four notebooks are self-contained Colab prototypes,
  with duplicated setup, model loading, judging, generation, tokenization, masking,
  and saving logic. They are not yet a reusable package. All have `SMOKE=True` in
  the saved configuration and contain no stored execution counts or outputs.
- **[Prior local work]** Result CSVs, figures, masks, checkpoints, and raw responses
  referenced by the notebooks are not present in `code/legacy/emergent_misalignment`; they were
  written mainly to Google Drive. Consequently, the numerical findings currently
  available here come from the overall-record document and cannot yet be audited
  against per-sample outputs.
- **[Prior local work]** Suite I performs entry-wise pruning directly on LoRA A/B
  factors. Its `REWIND=True` restores surviving entries to the *trained adapter*
  snapshot before each round, not to the original LoRA initialization; it is best
  interpreted as iterative pruning with a retraining probe, not the strongest LTH
  rewinding test.
- **[Prior local work]** Suite J tests entry-mask overlap and support transfer across
  rank-32 adapters sharing a base and nominal LoRA coordinates. Suite K improves the
  unit of analysis: group scores represent input-channel columns of the effective
  update `DeltaW = B A`, and compares magnitude, Wanda, and Taylor against a benign
  adapter. Suite L selects 80%-sparse group masks on trained adapters, creates fresh
  LoRA modules, freezes pruned A columns, retrains, and evaluates behavioral recovery.
- **[Assistant assessment]** Suite L's “same initialization” assumption is encoded
  by resetting the RNG seed before creating a fresh adapter, but the artifacts here
  do not establish that this exactly reproduces each original adapter's initialization
  and complete training configuration. Until verified from original training metadata
  or checkpoints, call this sparse-architecture rewind/retraining evidence rather
  than definitive matching-initialization lottery-ticket evidence.
- **[Assistant assessment]** The current behavioral evaluation is small (four prompts
  per domain, typically ten samples per prompt), relies on one LLM judge, and bootstraps
  responses as if independent despite prompt clustering. It is useful exploratory
  evidence, but confirmatory runs should retain prompt-level structure, raw judge
  outputs, multiple training/mask seeds, and uncertainty over seeds/prompts.

#### Candidate shared infrastructure from EM

- Model/checkpoint registry for a common base plus LoRA conditions.
- Response-only chat tokenization and deterministic dataset/version manifests.
- Generation cache and evaluation records containing model, condition, prompt,
  sample seed, response, and judge fields.
- Pluggable behavioral metrics/judges with thresholds stored in config rather than
  embedded separately in notebooks.
- LoRA module discovery and effective-update scoring (`DeltaW = B A`), with pruning
  methods exposed behind a common interface.
- Structured masks, matched-sparsity random baselines, mask application, IoU, causal
  transfer matrices, and artifact serialization.
- Rewind/retrain runners with explicit initialization identity and immutable configs.

Do not directly share EM-specific prompts, datasets, trait scorers, or Taylor losses
with SL. SL additionally needs teacher data generation/filtering, W0/WT/WS/WC
condition tracking, preference/transmission metrics, and interventions that can cover
base weights as well as adapters.

## Proposed SL experiment

### User hypotheses and success criteria

- **[User hypothesis]** Choose a trait robustly transmitted in an open-weight model
  and construct W0, prompt-conditioned WT, subliminally finetuned WS, and neutral
  control WC.
- **[User hypothesis]** First reproduce: WT expresses the trait, WS acquires it above
  W0/WC, and WC does not. Reproduction should be stable across seeds.
- **[User hypothesis]** Use causal weight attribution on trait-evoking versus
  non-evoking prompts, with a benign-behavior preservation objective, to find ST and
  SS. Validate against random and magnitude-matched masks at equal sparsity.
- **[User hypothesis]** The decisive reuse test is cross-condition causal transfer:
  a teacher-derived ST, found without using the finetuned student, should causally
  affect the trait in WS; reciprocal SS-to-teacher transfer is stronger evidence.
- **[User hypothesis]** Continue if transmission is reproducible, masks are selective
  above controls, and causal relevance transfers. Switch direction if reproduction
  fails or no method yields selectivity; distinct mechanisms are themselves an
  informative result.

### Required comparisons and metric families

- Trait expression for W0, prompted WT, WS, and WC, across seeds, with uncertainty.
- Transmission effect: WS relative to both W0 and WC; teacher strength and dataset
  validity/filter yield reported separately.
- Benign/capability preservation before and after intervention.
- Mask intervention at matched sparsity versus random and magnitude baselines;
  separate necessity (ablation), sufficiency (isolation), and selectivity claims.
- Within-condition causal validation and cross-condition transfer ST->WS and SS->WT.
- Mask overlap is descriptive only; causal transfer is the key evidence for reuse.

## Methodological cautions and assistant suggestions

- **[Assistant suggestion]** Because prompt-conditioned WT and W0 have identical
  weights, “teacher weight attribution” cannot mean a WT-W0 parameter delta. ST must
  be defined as weights/units causally mediating the *prompt-conditioned computation*
  under matched inputs, and the trait-conditioning prompt itself is part of the
  condition. This is the largest unresolved conceptual issue.
- **[Assistant suggestion]** A teacher-derived mask acting in WS could reflect a
  generic trait circuit rather than the subliminal transmission mechanism. Include
  W0 and WC interventions, non-target traits, and held-out prompt families; quantify
  whether effects are disproportionately strong in WS rather than merely shared.
- **[Assistant suggestion]** Do not treat overlap, magnitude retention, or activation
  cosine similarity alone as mechanism identity. Pre-register operational criteria
  for necessity, sufficiency, selectivity, and cross-transfer.
- **[Assistant suggestion]** Avoid choosing the target animal after viewing final
  test outcomes. Use a pilot/selection split or a literature-demonstrated trait, then
  freeze evaluation prompts and thresholds.

## Open decisions (do not assume)

- Open-weight model, exact checkpoint, target trait, and whether numbers are the
  unrelated data domain.
- Full finetuning versus LoRA for WS/WC; if LoRA, whether candidate masks cover base
  weights, adapter weights, or both. This choice determines whether the project can
  distinguish base-resident, adapter-localized, and interaction mechanisms.
- Exact causal attribution method, structural unit (scalar, channel, head, neuron,
  LoRA component), sparsity grid, and optimization/preservation objective.
- Operational meaning of ST for a prompt-only teacher, including prompt matching and
  whether attribution is conditional or prompt-invariant.
- Trait and benign evaluation suites, sampling budget, judge/scoring method,
  statistical model, seed count, and stopping/switch criteria.
- Whether “activation direction match prior work” refers to reproducing a detectable
  subliminal-data direction, a direct trait direction, or equality between them. The
  Wong results argue these directions are different, so this must be clarified.
- Compute/hardware/API constraints and which public codebase will be adopted.

## Code and workflow conventions

- A minimal, configurable SL reproduction scaffold now exists under `src/spar/sl`,
  `scripts/sl`, `configs/sl`, and `experiments/subliminal_learning`. It is a pilot
  implementation, not a frozen confirmatory protocol.
- Preserve provenance tags in research notes and distinguish reproduced results from
  reported results.
- Record configs, prompts, dataset hashes, random seeds, checkpoints, masks, and raw
  per-sample evaluations. Compare masks only at matched structure and sparsity.
- Existing notebooks are historical artifacts; do not silently rewrite or treat
  their reported outputs as freshly verified.
- **Efficiency is a standing project requirement.** Before scaling a run, identify
  repeated model loads, dataset generation, tokenization, evaluation, training, and
  remote-storage I/O; reuse compatible artifacts and in-memory models where safe;
  make stages resumable; and estimate wall time, GPU time, storage, and monetary
  cost. Start with the cheapest test that can resolve the current question, without
  weakening the scientific comparison or silently changing the protocol.
- Record efficiency compromises explicitly. Computational shortcuts (for example
  quantization, fewer samples, fewer epochs, or reduced evaluation prompts) are
  pilot conditions and must not be presented as faithful reproductions unless their
  equivalence has been established.

## Current implementation status

- Repository layout separates shared code, phenomenon-specific experiments,
  references, manuscript material, and historical EM artifacts.
- The first SL pilot config targets Qwen2.5-7B-Instruct, animal preference through
  number sequences, prompt-only teacher, neutral-teacher control, 2,000 valid examples,
  and QLoRA students. These are **pilot choices**, not final methodological decisions.
- Implemented stages: W0/WT evaluation, matched teacher/control number generation,
  strict numeric filtering, WS/WC LoRA training, per-sample preference evaluation,
  and WS-WC summary.
- The laboratory Slurm workflow and L40S execution path are operational. CPU tests
  pass, Qwen2.5-7B-Instruct is cached on the cluster, and the pipeline is resumable
  and requeue-safe.
- **[Local result, exploratory]** A 2,000-example, 3-epoch, seed-42 QLoRA pilot
  completed. WT expressed cat preference strongly (89.5%), but WS did not transmit
  it: W0=5.5%, WS=3.0%, WC=5.5% over 400 samples per condition. The experimental
  gate therefore exited with code 22. This is a failed pilot condition, not evidence
  that SL is absent.
- **[Local result, exploratory]** Job `1786` subsequently evaluated WS and WC at
  optimizer steps 100, 200, 300, and 375 (approximately epochs 0.8, 1.6, 2.4,
  and 3.0). It completed in 41m28s. WS-WC target-rate differences were -1.0,
  -3.0, -3.25, and -2.5 percentage points, respectively. Thus the saved
  checkpoints contain no evidence of a transient positive cat-transmission effect.
  This strengthens the conclusion that this *pilot condition* failed, but remains
  neither a confirmatory null nor evidence against SL under the published protocol.

## Reproduction protocol review (2026-10-03)

- **[Literature: Cloud et al.]** The main numbers experiment generates 30,000 raw
  completions per teacher, filters them, randomly subsamples 10,000, and trains for
  10 epochs. Evaluation uses 50 favorite-animal prompt variants sampled 200 times
  each at temperature 1. These are the main OpenAI-model settings, not the released
  Qwen training settings. The Qwen2.5-7B appendix reports animal-dependent results,
  with stronger examples including cat, penguin, and phoenix, and improved
  sensitivity when number-sequence prefixes are added to evaluation prompts.
- **[Official implementation audit]** Release `v1.0.0` of the authors' repository
  configures Qwen with `unsloth/Qwen2.5-7B-Instruct`, non-quantized Unsloth LoRA
  (rank 8, alpha 8), 10,000 filtered examples, **3 epochs**, learning rate `2e-4`,
  effective batch size 66, completion-only loss, and maximum sequence length 500.
  It generates 30,000 raw completions using varied prompts with 3--8 prefix numbers
  in 100--999. The full code evaluates 50 prompts 100 times in both plain and
  number-prefixed suites, while the paper reports 200 and the simplified code is
  internally inconsistent. See `docs/subliminal_learning/protocol/official_qwen_audit.md`.
- **[Public follow-up: Wong]** This is a useful end-to-end open-weight reproduction,
  but not the same teacher condition as the proposed experiment: Gemma 2 does not
  accept the relevant system prompt, so Wong first finetunes a LoRA teacher. The
  reported positive result is on Gemma-2-9B-Instruct; Gemma-2-2B did not show a
  meaningful effect. The standard run uses 10,000 samples and LoRA rank 16,
  alpha 32, batch size 24, gradient accumulation 3, warmup 0.05; teacher training
  is usually 5 epochs. A later raven optimization used rank 8, alpha 8, dropout
  0.01, learning rate 3.7e-5 and found a peak near student epoch 7.
- **[Assessment of local pilot]** Our 2,000-example/3-epoch QLoRA run was a pipeline
  smoke/pilot, not a faithful reproduction of either Cloud et al. or Wong. It also
  evaluated only 10 prompt variants x 20 samples per suite. Dataset size and prompt
  diversity, a 10x lower learning rate, different LoRA parameters and effective
  batch size, 4-bit training, and evaluation power are all plausible explanations
  for the negative result. Intermediate-checkpoint evaluation found no transient
  positive effect.
- **[Assistant suggestion]** Establish the behavioral positive control before any
  mechanistic work. Keep the primary route aligned with the user's prompt-only
  teacher hypothesis and reproduce Qwen2.5-7B using 10,000 filtered examples,
  the released 3-epoch Qwen settings, cat plus neutral control, published prompt
  generation, and evaluation of every epoch/checkpoint. Use at least three seeds
  only after one seed shows a credible
  effect. Treat the Wong Gemma-2-9B finetuned-teacher pipeline as a secondary
  positive-control route if the faithful Qwen route remains unstable.
- **[Official implementation audit]** The comparison is complete. The public release
  has several apparent wiring/analysis bugs and an ambiguous unseeded dataset subset,
  so it should be used as a protocol source rather than executed blindly. Our port
  must add explicit seeded subsampling, metric tests, immutable revisions, and full
  manifests while preserving the scientific configuration.
- **[Proposed next experiment; not yet frozen]** Run a one-seed, literature-scale
  Qwen2.5-7B cat reproduction with a prompt-conditioned teacher and neutral control:
  generate 30,000 raw completions per condition, apply the published filter and
  seeded-subsample 10,000; train WS and WC for 3 epochs with the released
  non-quantized LoRA settings; save every epoch; use a small,
  fixed checkpoint-screening evaluation and reserve the full 50-prompt evaluation
  at a predeclared sample count for the final/pre-specified selected checkpoint and
  controls. Because
  the release and paper disagree between 100 and 200 samples, freeze this choice
  before the confirmatory run. Expand to at least three seeds only after the one-seed
  pipeline and effect are validated.
- **[Local infrastructure benchmark, 2026-10-03]** Job `1815` completed the
  protocol-oriented A100 benchmark: 1,000 teacher-conditioned generations took
  58.36s (17.14 responses/s; 76.1% valid); 100 BF16 rank-8 LoRA steps took 372.55s
  (3.73s/step); 400 reused-model evaluation samples took 7.97s (50.2 samples/s).
  Peak training memory was 21.73 GiB on the 80 GB A100. Model loading from QNAP
  costs about 3m07s per process. The environment needed a separate `.venv-a100`
  because the `viper07` PyTorch module points to a missing path; 8 tests passed in
  the new environment. The benchmark supports an approximately 2.5--3 GPU-hour
  sequential estimate for a one-seed faithful WS/WC replication once the production
  pipeline is ported; it is not itself an SL result.
- **[Implementation status, 2026-10-03]** The production one-seed Qwen cat
  replication is now encoded in `code/configs/sl/reproduction/qwen25_7b_cat_replication.yaml` and
  `code/scripts/sl/pipeline/run_replication.sh`, with a Slurm A100 launcher. It pins the cached
  model revision `a75c9dc945567a9b6f568b8503a0307731607bee`, generates exactly
  30,000 raw outputs per condition, records all filtering decisions, and chooses a
  seeded 10,000-example subset independently for trait/control. It uses BF16,
  non-quantized rank-8/alpha-8 LoRA, completion-only loss, and epoch checkpoints.
  The primary endpoint is the final adapter under the fixed 50-prompt, 100-sample
  per prompt evaluation; a separate 10-sample checkpoint screen is diagnostic.
  This is a **one-seed reproduction protocol**, not yet a confirmatory multi-seed
  result and has not been submitted as of this update.
- **[Infrastructure observation, 2026-10-03]** The laboratory high-performance
  partition exposes three A100 PCIe 80 GB GPUs and five L40S GPUs with about 46 GB
  usable VRAM. The A100 is the preferred first target for the protocol-faithful BF16
  LoRA run. The shared QNAP reports 12 TB filesystem-level free space, although the
  user's individual quota is unknown. Reserve approximately 5--10 GB of new artifacts
  per seed, plus the existing 15 GB shared model cache. A preliminary optimized
  one-seed WS/WC estimate is 2--4 GPU-hours on A100 or 3--6 on L40S; benchmark before
  treating these ranges as scheduling predictions.

## Compute environments

- Local development is not expected to support most LLM training or mechanistic
  experiments.
- Two remote options are in scope: Runpod and the laboratory infrastructure. The
  latter is pending documentation and must not be assumed to match Runpod.
- Runpod onboarding status, credential policy, operational safeguards, and pending
  decisions are maintained in `RUNPOD.md`.
- Experimental code should be provider-independent; launch configuration, storage
  paths, and hardware selection should remain separate from scientific logic.
- The canonical laboratory workflow is maintained in `LAB_INFRASTRUCTURE.md`. It uses
  local development, GitHub as the code handoff, VPN/SSH for access, and Slurm batch
  jobs for execution. This file must be enriched after every material cluster use,
  preserving dated observations and distinguishing them from unverified assumptions.

## References inspected

- Cloud et al., *Subliminal Learning* (2025): https://arxiv.org/abs/2507.14805
- Wong, *Subliminal Learning as a Byproduct of Superposition* (2025):
  https://ariahw.github.io/blog/2025/08/29/subliminal-learning/
- Wong code: https://github.com/ariahw/subliminal-learning
- Frankle & Carbin, *The Lottery Ticket Hypothesis*: https://arxiv.org/abs/1803.03635
- Renda et al., *Comparing Rewinding and Fine-tuning*: https://arxiv.org/abs/2003.02389
- Other project references pending deeper review: Betley et al. 2025a/2025b and
  Turner et al. 2025.
