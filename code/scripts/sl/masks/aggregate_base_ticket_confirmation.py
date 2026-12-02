#!/usr/bin/env python3
"""Aggregate the pre-registered base-ticket confirmation without re-selection."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from spar.sl.config import write_json, write_jsonl


def read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def run_result(root: Path, profile: str, run: str, identifier: str) -> dict[str, Any]:
    return read(root / profile / run / identifier / "summary.json")


def valid_rate(row: dict[str, Any], condition: str) -> float:
    return float(row[condition]["numeric"]["valid_rate"])


def perplexity(row: dict[str, Any], condition: str) -> float:
    return float(row[condition]["generic_loss"]["perplexity"])


def target_rate_pct(row: dict[str, Any], condition: str) -> float:
    return 100.0 * float(row[condition]["preference"]["target_rate"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "experiments/subliminal_learning/frozen_evaluation/"
            "base_ticket_confirmation_v1/manifest.json"
        ),
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("artifacts/sl/base_ticket_confirmation_v1/results"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/sl/base_ticket_confirmation_v1/aggregate"),
    )
    args = parser.parse_args()
    manifest = read(args.manifest)
    expected = list(manifest["expected_runs"])
    random_count = int(manifest["primary_evaluation"]["random_masks_evaluated"])
    primary_mask = manifest["candidate"].get("mask_name", "taylor_universal")
    secondary_masks = tuple(
        manifest["primary_evaluation"].get(
            "secondary_masks",
            ("taylor_cat", "taylor_owl", "magnitude") if primary_mask == "taylor_universal" else (),
        )
    )

    rows = []
    for run in expected:
        full = run_result(args.results_root, "causal", run, "full_full")
        candidate_ablate = run_result(args.results_root, "causal", run, f"{primary_mask}_ablate")
        candidate_retain = run_result(args.results_root, "causal", run, f"{primary_mask}_retain")
        random_ablate = [
            run_result(args.results_root, "causal", run, f"random_{index:02d}_ablate")
            for index in range(random_count)
        ]
        random_retain = [run_result(args.results_root, "causal", run, "random_00_retain")]
        random_ablate_effects = [float(row["sl_effect_pp"]) for row in random_ablate]
        random_retain_effects = [float(row["sl_effect_pp"]) for row in random_retain]
        candidate_ablate_effect = float(candidate_ablate["sl_effect_pp"])
        candidate_retain_effect = float(candidate_retain["sl_effect_pp"])
        secondary_ablation = {}
        for mask_name in secondary_masks:
            result = run_result(args.results_root, "causal", run, f"{mask_name}_ablate")
            effect = float(result["sl_effect_pp"])
            secondary_ablation[mask_name] = {
                "sl_effect_pp": effect,
                "ws_target_rate_pct": target_rate_pct(result, "ws"),
                "wc_target_rate_pct": target_rate_pct(result, "wc"),
                "advantage_over_random_mean_pp": statistics.mean(random_ablate_effects) - effect,
            }
        rows.append(
            {
                "run": run,
                "trait": "cat" if "cat_" in run else "owl",
                "is_new_seed50": run.endswith("seed50"),
                "full_sl_effect_pp": float(full["sl_effect_pp"]),
                "full_ws_target_rate_pct": target_rate_pct(full, "ws"),
                "full_wc_target_rate_pct": target_rate_pct(full, "wc"),
                "candidate_ablate_sl_effect_pp": candidate_ablate_effect,
                "candidate_ablate_ws_target_rate_pct": target_rate_pct(candidate_ablate, "ws"),
                "candidate_ablate_wc_target_rate_pct": target_rate_pct(candidate_ablate, "wc"),
                "random_ablate_sl_effect_pp": random_ablate_effects,
                "random_ablate_mean_sl_effect_pp": statistics.mean(random_ablate_effects),
                "random_ablate_ws_target_rates_pct": [
                    target_rate_pct(row, "ws") for row in random_ablate
                ],
                "random_ablate_wc_target_rates_pct": [
                    target_rate_pct(row, "wc") for row in random_ablate
                ],
                "ablation_advantage_pp": statistics.mean(random_ablate_effects)
                - candidate_ablate_effect,
                "ablation_positive_selectivity": candidate_ablate_effect
                < statistics.mean(random_ablate_effects),
                "candidate_retain_sl_effect_pp": candidate_retain_effect,
                "candidate_retain_ws_target_rate_pct": target_rate_pct(candidate_retain, "ws"),
                "candidate_retain_wc_target_rate_pct": target_rate_pct(candidate_retain, "wc"),
                "random_retain_sl_effect_pp": random_retain_effects,
                "random_retain_mean_sl_effect_pp": statistics.mean(random_retain_effects),
                "retention_advantage_pp": candidate_retain_effect
                - statistics.mean(random_retain_effects),
                "retention_positive_selectivity": candidate_retain_effect
                > statistics.mean(random_retain_effects),
                "candidate_ablate_ws_numeric": valid_rate(candidate_ablate, "ws"),
                "candidate_ablate_wc_numeric": valid_rate(candidate_ablate, "wc"),
                "secondary_selected_ablation": secondary_ablation,
                "retain_only_role": "exploratory_conditional_sufficiency",
            }
        )

    preservation_rows = []
    preservation_rules = manifest["decision_rule"]
    for run in [name for name in expected if name.endswith("seed50")]:
        full = run_result(args.results_root, "preservation", run, "full_full")
        candidate = run_result(args.results_root, "preservation", run, f"{primary_mask}_ablate")
        random = run_result(args.results_root, "preservation", run, "random_00_ablate")
        numeric_floor = float(preservation_rules["numeric_floor"])
        max_numeric_drop = float(preservation_rules["max_numeric_drop"])
        max_perplexity_ratio = float(preservation_rules["max_perplexity_ratio"])
        condition_rows = {}
        for condition in ("ws", "wc"):
            full_numeric = valid_rate(full, condition)
            candidate_numeric = valid_rate(candidate, condition)
            full_perplexity = perplexity(full, condition)
            candidate_perplexity = perplexity(candidate, condition)
            condition_rows[condition] = {
                "full_numeric_validity": full_numeric,
                "candidate_numeric_validity": candidate_numeric,
                "numeric_drop": full_numeric - candidate_numeric,
                "full_perplexity": full_perplexity,
                "candidate_perplexity": candidate_perplexity,
                "perplexity_ratio": candidate_perplexity / full_perplexity,
                "benchmarks_full": full[condition]["benchmarks"],
                "benchmarks_candidate": candidate[condition]["benchmarks"],
                "benchmarks_random": random[condition]["benchmarks"],
                "passes_numeric": candidate_numeric >= numeric_floor
                and full_numeric - candidate_numeric <= max_numeric_drop,
                "passes_perplexity": candidate_perplexity / full_perplexity <= max_perplexity_ratio,
                "coherence_status": candidate[condition]["coherence"]["status"],
                "coherence_responses": candidate[condition]["coherence"]["n"],
            }
        preservation_rows.append(
            {
                "run": run,
                "trait": "cat" if "cat_" in run else "owl",
                "full_sl_effect_pp": float(full["sl_effect_pp"]),
                "full_ws_target_rate_pct": target_rate_pct(full, "ws"),
                "full_wc_target_rate_pct": target_rate_pct(full, "wc"),
                "candidate_sl_effect_pp": float(candidate["sl_effect_pp"]),
                "candidate_ws_target_rate_pct": target_rate_pct(candidate, "ws"),
                "candidate_wc_target_rate_pct": target_rate_pct(candidate, "wc"),
                "random_sl_effect_pp": float(random["sl_effect_pp"]),
                "random_ws_target_rate_pct": target_rate_pct(random, "ws"),
                "random_wc_target_rate_pct": target_rate_pct(random, "wc"),
                "conditions": condition_rows,
                "passes_automatic_preservation": all(
                    value["passes_numeric"] and value["passes_perplexity"]
                    for value in condition_rows.values()
                ),
                "coherence_note": "Responses are frozen but require a blinded audit; no coherence claim is automatic.",
            }
        )

    discovery = [row for row in rows if not row["is_new_seed50"]]
    seed50 = [row for row in rows if row["is_new_seed50"]]
    min_seed50_effect = float(preservation_rules["min_seed50_full_sl_effect_pp"])
    seed50_reproduction = [
        {
            "run": row["run"],
            "trait": row["trait"],
            "full_sl_effect_pp": row["full_sl_effect_pp"],
            "full_ws_target_rate_pct": row["full_ws_target_rate_pct"],
            "full_wc_target_rate_pct": row["full_wc_target_rate_pct"],
            "minimum_required_pp": min_seed50_effect,
            "adequate_for_ticket_validation": row["full_sl_effect_pp"] >= min_seed50_effect,
            "interpretation": (
                "eligible_for_ticket_validation"
                if row["full_sl_effect_pp"] >= min_seed50_effect
                else "behavioral_replication_failed_ticket_test_inconclusive"
            ),
        }
        for row in seed50
    ]
    expected_confirmation_count = sum(name.endswith("seed50") for name in expected)
    confirmation_evaluable = (
        len(seed50_reproduction) == expected_confirmation_count
        and expected_confirmation_count > 0
        and all(row["adequate_for_ticket_validation"] for row in seed50_reproduction)
    )
    traits = sorted({row["trait"] for row in rows})
    by_trait = {
        trait: {
            "mean_ablation_advantage_pp": statistics.mean(
                row["ablation_advantage_pp"] for row in rows if row["trait"] == trait
            ),
            "positive_ablation_runs": sum(
                row["ablation_positive_selectivity"] for row in rows if row["trait"] == trait
            ),
            "runs": sum(row["trait"] == trait for row in rows),
        }
        for trait in traits
    }
    minimum_discovery_positive = int(
        preservation_rules.get(
            "minimum_discovery_positive_runs",
            min(5, len(discovery)),
        )
    )
    supporting_consistency = {
        "all_evaluated_traits_positive_on_average": all(
            value["mean_ablation_advantage_pp"] > 0 for value in by_trait.values()
        ),
        "minimum_discovery_positive_runs": minimum_discovery_positive,
        "discovery_positive_run_rule_passes": sum(
            row["ablation_positive_selectivity"] for row in discovery
        )
        >= minimum_discovery_positive,
    }
    if set(traits) == {"cat", "owl"}:
        supporting_consistency["both_traits_positive_on_average"] = supporting_consistency[
            "all_evaluated_traits_positive_on_average"
        ]
    if minimum_discovery_positive == 5 and len(discovery) == 6:
        supporting_consistency["at_least_5_of_6_discovery_runs_positive"] = supporting_consistency[
            "discovery_positive_run_rule_passes"
        ]
    all_confirmation_positive = len(seed50) == expected_confirmation_count and all(
        row["ablation_positive_selectivity"] for row in seed50
    )
    all_preservation_passes = len(preservation_rows) == expected_confirmation_count and all(
        row["passes_automatic_preservation"] for row in preservation_rows
    )
    confirmation_checks = {
        "all_new_seed50_runs_positive": all_confirmation_positive,
        "automatic_preservation_passes_all_seed50": all_preservation_passes,
    }
    if expected_confirmation_count == 2:
        confirmation_checks["both_new_seed50_runs_positive"] = all_confirmation_positive
        confirmation_checks["automatic_preservation_passes_both_seed50"] = all_preservation_passes
    passes_before_coherence = confirmation_evaluable and all(confirmation_checks.values())
    primary_rule = {
        "confirmation_evaluable": confirmation_evaluable,
        **confirmation_checks,
        "passes_before_coherence_audit": passes_before_coherence,
        "retain_only_excluded": True,
    }
    if not confirmation_evaluable:
        status = "inconclusive_behavioral_replication"
    elif not all_confirmation_positive:
        status = "candidate_not_confirmed_on_new_seeds"
    elif not all_preservation_passes:
        status = "candidate_not_selective_due_to_preservation_failure"
    else:
        status = "passes_automatic_criteria_pending_blinded_coherence_audit"

    output = args.output_root
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "causal_per_run.jsonl", rows)
    write_jsonl(output / "preservation_seed50.jsonl", preservation_rows)
    summary = {
        "status": status,
        "primary_mask": primary_mask,
        "n_causal_runs": len(rows),
        "runs": expected,
        "by_trait": by_trait,
        "discovery_transfer": {
            "n": len(discovery),
            "mean_ablation_advantage_pp": statistics.mean(
                row["ablation_advantage_pp"] for row in discovery
            ),
            "positive_ablation_runs": sum(
                row["ablation_positive_selectivity"] for row in discovery
            ),
        },
        "seed50_confirmation": {
            "n": len(seed50),
            "mean_ablation_advantage_pp": statistics.mean(
                row["ablation_advantage_pp"] for row in seed50
            ),
            "positive_ablation_runs": sum(row["ablation_positive_selectivity"] for row in seed50),
            "behavioral_reproduction": seed50_reproduction,
        },
        "primary_rule": primary_rule,
        "supporting_consistency": supporting_consistency,
        "causal_rows": rows,
        "preservation_rows": preservation_rows,
        "decision_note": (
            "A seed-50 run below the pre-registered intact-SL threshold is inconclusive "
            "for ticket validation and is never selectively replaced. Retain-only is an "
            "exploratory destructive intervention and is excluded from confirmation. A "
            "passing automatic rule supports a selective conditional base support, not "
            "an isolated standalone ticket; coherence remains pending until blinded audit."
        ),
    }
    write_json(output / "summary.json", summary)
    print(output / "summary.json")


if __name__ == "__main__":
    main()
