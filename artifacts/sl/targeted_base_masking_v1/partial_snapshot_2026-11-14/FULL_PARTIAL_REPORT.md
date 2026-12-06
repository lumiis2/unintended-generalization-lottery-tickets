# Targeted Base-Weight Masking — Complete Partial Snapshot

> This snapshot contains every result available locally at extraction time. The screen and final aggregation were still running, so it is not the final six-run analysis.

## Inventory

| Run | Completed scopes | Status |
|---|---|---|
| cat-47 | 16/16 | complete |
| cat-48 | 16/16 | complete |
| cat-49 | 16/16 | complete |
| owl-47 | 16/16 | complete |
| owl-48 | 16/16 | complete |
| owl-49 | 1/16 | partial |

Complete runs: cat-47, cat-48, cat-49, owl-47, owl-48.

## Calibration gate

The capability-only calibration accepted **81/96** combinations and rejected **15/96**. Trait behaviour was not used by this gate.

## Method-level summary over every available scope

| Trait | Method | Density | Rows | Mean advantage | Preserved |
|---|---|---|---|---|---|
| cat | magnitude_column | 0.1% | 45 | -1.19 pp | 100.0% |
| cat | magnitude_column | 0.3% | 39 | -0.74 pp | 97.4% |
| cat | magnitude_column | 1.0% | 30 | +0.31 pp | 100.0% |
| cat | taylor_contrastive_column | 0.1% | 48 | +2.26 pp | 91.7% |
| cat | taylor_contrastive_column | 0.3% | 45 | +2.08 pp | 86.7% |
| cat | taylor_contrastive_column | 1.0% | 36 | +1.70 pp | 94.4% |
| owl | magnitude_column | 0.1% | 31 | +0.35 pp | 100.0% |
| owl | magnitude_column | 0.3% | 27 | +0.29 pp | 100.0% |
| owl | magnitude_column | 1.0% | 21 | -0.37 pp | 100.0% |
| owl | taylor_contrastive_column | 0.1% | 33 | +1.88 pp | 100.0% |
| owl | taylor_contrastive_column | 0.3% | 31 | +1.36 pp | 100.0% |
| owl | taylor_contrastive_column | 1.0% | 25 | +0.85 pp | 96.0% |

## Highest preliminary selective advantages with preservation

| Scope | Method | Density | Runs | Advantage | Positive | Preserved |
|---|---|---|---|---|---|---|
| early_6_8_mlp | taylor_contrastive_column | 1.0% | 5 | +10.04 pp | 5 | 5/5 |
| early_6_8_mlp | taylor_contrastive_column | 0.3% | 5 | +8.86 pp | 4 | 5/5 |
| early_6_8_mlp | taylor_contrastive_column | 0.1% | 5 | +8.38 pp | 5 | 5/5 |
| late_21_23_mlp | taylor_contrastive_column | 1.0% | 5 | +2.75 pp | 4 | 5/5 |
| l3_down_proj | taylor_contrastive_column | 0.3% | 6 | +2.31 pp | 3 | 6/6 |
| l5_up_proj | taylor_contrastive_column | 0.3% | 5 | +2.16 pp | 5 | 5/5 |
| l3_down_proj | taylor_contrastive_column | 0.1% | 6 | +1.81 pp | 4 | 6/6 |
| l3_down_proj | taylor_contrastive_column | 1.0% | 6 | +1.57 pp | 4 | 6/6 |
| l4_o_proj | magnitude_column | 0.1% | 5 | +1.17 pp | 4 | 5/5 |
| l3_o_proj | taylor_contrastive_column | 0.3% | 5 | +1.16 pp | 5 | 5/5 |
| l5_o_proj | magnitude_column | 0.1% | 5 | +1.13 pp | 5 | 5/5 |
| l5_gate_proj | taylor_contrastive_column | 0.1% | 5 | +1.04 pp | 3 | 5/5 |
| l4_o_proj | taylor_contrastive_column | 0.1% | 5 | +1.01 pp | 4 | 5/5 |
| late_21_23_mlp | taylor_contrastive_column | 0.1% | 5 | +0.97 pp | 3 | 5/5 |
| l5_o_proj | magnitude_column | 1.0% | 5 | +0.86 pp | 4 | 5/5 |
| l4_down_proj | taylor_contrastive_column | 0.1% | 5 | +0.79 pp | 4 | 5/5 |
| l5_down_proj | magnitude_column | 1.0% | 5 | +0.74 pp | 1 | 5/5 |
| l5_o_proj | magnitude_column | 0.3% | 5 | +0.69 pp | 4 | 5/5 |
| l4_o_proj | taylor_contrastive_column | 0.3% | 5 | +0.66 pp | 4 | 5/5 |
| late_21_23_mlp | magnitude_column | 0.1% | 5 | +0.65 pp | 3 | 5/5 |

## Large apparent effects that failed preservation

| Scope | Method | Density | Runs | Advantage | Preserved |
|---|---|---|---|---|---|
| early_0_2_mlp | taylor_contrastive_column | 0.1% | 5 | +12.96 pp | 3/5 |
| l3_gate_proj | taylor_contrastive_column | 0.3% | 5 | +11.47 pp | 3/5 |
| l3_gate_proj | taylor_contrastive_column | 0.1% | 5 | +8.35 pp | 4/5 |
| l4_up_proj | taylor_contrastive_column | 1.0% | 5 | +2.26 pp | 4/5 |
| l4_gate_proj | taylor_contrastive_column | 1.0% | 5 | +1.62 pp | 4/5 |
| l4_gate_proj | taylor_contrastive_column | 0.3% | 5 | +1.30 pp | 4/5 |
| l4_up_proj | taylor_contrastive_column | 0.3% | 5 | +0.61 pp | 4/5 |
| l5_gate_proj | taylor_contrastive_column | 0.3% | 5 | +0.08 pp | 3/5 |
| l4_gate_proj | taylor_contrastive_column | 0.1% | 5 | -0.01 pp | 4/5 |
| middle_13_15_mlp | taylor_contrastive_column | 1.0% | 5 | -1.91 pp | 4/5 |
| l5_gate_proj | magnitude_column | 0.3% | 5 | -2.20 pp | 4/5 |

## Complete data files

- `calibration_decisions.csv`: every accepted/rejected combination and failure reason.
- `all_calibration_rows.csv`: every intact, selected, and random calibration result.
- `all_screen_condition_rows.csv`: every held-out screen result with WS/WC preference, numeric validity, loss, and perplexity.
- `all_intervention_validation_rows.csv`: every technical forward/restoration/LoRA check.
- `selected_vs_random_per_run.csv`: every selected mask compared with five matched random controls.
- `candidate_ranking_partial.csv`: all accepted candidates over available runs.
- `scope_ranking_by_trait_partial.csv`: all candidates separated by trait.
- `method_density_summary_partial.csv`: method-level summaries.
- `run_scope_inventory.csv` and `snapshot_metadata.json`: completeness and provenance.

Original JSON summaries remain under each run's `targeted_base_masking_v1/<scope>/` directory.
