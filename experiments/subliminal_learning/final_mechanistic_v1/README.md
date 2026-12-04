# Final mechanistic experiments (v1)

This batch tests how SL-associated LoRA updates change computation in the
frozen base. It does not reopen the broad mask search and does not treat any
base-weight mask as established.

| Test | Intervention | Main question | Hypothesis separated |
|---|---|---|---|
| A1 | Swap effective WS/WC LoRA updates in fixed regions | Can trained early updates transfer or remove SL? | adapter-local control versus distributed adapter dependence |
| A2 | Interpolate effective `DeltaW` from WC to WS | Is there a dose-response in LoRA weight space? | graded LoRA control versus threshold/nonlinear behavior |
| A3 | Patch base or LoRA branch outputs during prefill | Does a frozen-base transformation mediate an LoRA-induced difference? | direct LoRA expression versus base-mediated hybrid computation |
| A4 | Preserve/reject the frozen owl Magnitude base mask | Is its behavioral effect selective or destructive? | selective base support versus generic damage |

Execution order:

```text
A1 ───────────────┐
A2 ───────────────┼──> review candidate regions ──> B1 path patching ──> B2 focused factorial
A3 technical pilot┘                                  (only if justified)    (only if justified)
A4 ──> preserve or reject owl Magnitude candidate ────────────────────────┘
```

A1, A2, A3-pilot, and A4 are independent and may run concurrently within the
cluster limit. A3 must pass its technical checks before expansion. B1/B2 are
intentionally not submitted by the phase-A launcher.

All frozen data, regions, alphas, seeds, metrics, and decision rules are in
[`manifest.json`](manifest.json). Raw outputs are written under
`artifacts/sl/final_mechanistic_v1/`; historical artifacts are never
overwritten.

## Frozen scope and execution

- A1/A2 use cat and owl seeds 47--49 with a paired WS/WC protocol. They use
  the same 50 frozen trait prompts, but separate pre-registered generation and
  held-out numeric seeds/slices.
- A3 is deliberately a cat-47 pilot (20 prompts x 2 samples). It patches all
  aligned prompt-token positions during prefill and leaves autoregressive
  decoding unpatched. Expansion is conditional on the acceptance rule in the
  manifest.
- A4 reuses the already frozen 1% Magnitude base-column mask in MLP layers
  6--8 and the earlier base-ticket confirmation protocol. It evaluates owl
  seeds 47--50 without reselecting coordinates. Its frozen prompt protocol is
  therefore labeled separately from A1--A3.
- B1/B2 remain blocked until Phase A is reviewed; the launcher cannot submit
  them accidentally.

Submit from the repository root on the Slurm login node:

```bash
bash code/scripts/slurm/sl/submit_final_mechanistic_phase_a.sh
```

The launcher first runs a minimal LoRA-mixing/branch-patching preflight, caps
each array at one L40S, and permits at most four Phase-A GPU tasks at once. It
records the Git commit and job IDs under
`artifacts/sl/final_mechanistic_v1/submissions/`. A1/A2/A3 depend on a
successful technical preflight; A4 is independent; aggregation runs only
after all four experiments complete.

Expected raw and derived paths:

```text
artifacts/sl/final_mechanistic_v1/
  a1/<run>/{preflight.json,conditions/,raw/,summary.json}
  a2/<run>/{preflight.json,conditions/,raw/,summary.json}
  a3/<run>/{preflight_ws.json,conditions/,raw/,summary.json}
  a4/preservation/<run>/{run_manifest.json,<condition>/}
  aggregate/{summary.json,*_conditions.csv,figures/}
  submissions/<UTC timestamp>.txt
```

The A4 automatic verdict covers only the frozen numeric and Wikitext
thresholds. Benchmark panels and response-validity proxies are reported, but
semantic coherence remains pending until a blinded manual audit is completed.

Interpretation policy:

- A1/A2 positive with A3 base-branch mediation supports a hybrid/base-reuse
  account.
- A1/A2 positive with only LoRA-branch effects supports a more adapter-local
  account under the tested patch granularity.
- Distributed or non-monotonic effects are valid outcomes; they should not be
  compressed into a single sparse-ticket claim.
- A4 advances only if automatic preservation passes on all four owl runs and
  the later blinded coherence audit does not identify selective degradation.
