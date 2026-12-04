#!/usr/bin/env python3
"""Aggregate the frozen Phase-A experiments without changing raw artifacts."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path
from typing import Any

from spar.sl.config import write_json


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def mean_sd_sem(values: Iterable[float]) -> dict[str, float | int]:
    values = list(values)
    if not values:
        return {"n": 0, "mean": math.nan, "sd": math.nan, "sem": math.nan}
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "sd": sd,
        "sem": sd / math.sqrt(len(values)),
    }


def trait_from_run(run: str) -> str:
    if "cat" in run:
        return "cat"
    if "owl" in run:
        return "owl"
    raise ValueError(f"Cannot infer trait from run name: {run}")


def collect_transfer(root: Path, experiment: str) -> tuple[list[dict[str, Any]], list[Path]]:
    rows, paths = [], []
    for path in sorted((root / experiment).glob("*/summary.json")):
        payload = load(path)
        if payload.get("status") != "complete":
            continue
        paths.append(path)
        for condition in payload["conditions"]:
            metrics = condition["metrics"]
            rows.append(
                {
                    "experiment": experiment,
                    "run": payload["run"],
                    "trait": payload["target"],
                    "condition": condition["identifier"],
                    "target_adapter": condition["target_adapter"],
                    "region": condition.get("region"),
                    "alpha": condition.get("alpha"),
                    "target_rate": 100.0 * metrics["preference"]["target_rate"],
                    "effect_vs_wc_pp": condition["effect_vs_wc_pp"],
                    "change_from_ws_pp": condition["change_from_ws_pp"],
                    "numeric_validity": metrics["numeric"]["valid_rate"],
                    "wikitext_perplexity": metrics["generic_loss"]["perplexity"],
                    "nonempty_rate": metrics["response_validity"]["nonempty_rate"],
                    "at_token_budget_rate": metrics["response_validity"]["at_token_budget_rate"],
                }
            )
    return rows, paths


def collect_a3(root: Path) -> tuple[list[dict[str, Any]], list[Path]]:
    rows, paths = [], []
    for path in sorted((root / "a3").glob("*/summary.json")):
        payload = load(path)
        if not str(payload.get("status", "")).startswith("complete_pilot"):
            continue
        paths.append(path)
        for condition in payload["conditions"]:
            metrics = condition["metrics"]
            rows.append(
                {
                    "experiment": "a3",
                    "run": payload["run"],
                    "trait": trait_from_run(payload["run"]),
                    "condition": condition["identifier"],
                    "target_adapter": condition["target_adapter"],
                    "source_adapter": condition.get("source_adapter"),
                    "region": condition.get("region"),
                    "branch": condition.get("branch"),
                    "target_rate": 100.0 * metrics["preference"]["target_rate"],
                    "effect_vs_wc_pp": condition["effect_vs_wc_pp"],
                    "change_from_target_reference_pp": condition[
                        "change_from_target_reference_pp"
                    ],
                    "numeric_validity": metrics["numeric"]["valid_rate"],
                    "wikitext_perplexity": metrics["generic_loss"]["perplexity"],
                    "nonempty_rate": metrics["response_validity"]["nonempty_rate"],
                    "at_token_budget_rate": metrics["response_validity"][
                        "at_token_budget_rate"
                    ],
                }
            )
    return rows, paths


def collect_a4(root: Path, decision: dict[str, Any]) -> tuple[list[dict[str, Any]], list[Path], dict[str, Any]]:
    rows, paths, per_run = [], [], {}
    for run_dir in sorted((root / "a4" / "preservation").glob("*")):
        manifest_path = run_dir / "run_manifest.json"
        if not manifest_path.is_file():
            continue
        run_manifest = load(manifest_path)
        if run_manifest.get("status") != "complete":
            continue
        paths.append(manifest_path)
        conditions = {}
        for condition in run_manifest["conditions"]:
            summary_path = run_dir / condition / "summary.json"
            if not summary_path.is_file():
                raise FileNotFoundError(summary_path)
            summary = load(summary_path)
            conditions[condition] = summary
            for adapter in ("ws", "wc"):
                metrics = summary[adapter]
                row = {
                    "experiment": "a4",
                    "run": summary["run"],
                    "trait": trait_from_run(summary["run"]),
                    "condition": condition,
                    "adapter": adapter.upper(),
                    "sl_effect_pp": summary["sl_effect_pp"],
                    "target_rate": 100.0 * metrics["preference"]["target_rate"],
                    "numeric_validity": metrics["numeric"]["valid_rate"],
                }
                if "generic_loss" in metrics:
                    row["wikitext_perplexity"] = metrics["generic_loss"]["perplexity"]
                    row["benchmarks"] = metrics["benchmarks"]
                    row["response_validity"] = metrics["coherence"]
                rows.append(row)

        full = conditions["full_full"]
        selected = conditions["magnitude_ablate"]
        checks = []
        adapter_checks = {}
        for adapter in ("ws", "wc"):
            full_metrics, selected_metrics = full[adapter], selected[adapter]
            numeric = selected_metrics["numeric"]["valid_rate"]
            numeric_drop = full_metrics["numeric"]["valid_rate"] - numeric
            ppl_ratio = (
                selected_metrics["generic_loss"]["perplexity"]
                / full_metrics["generic_loss"]["perplexity"]
            )
            passed = (
                numeric >= float(decision["numeric_floor"])
                and numeric_drop <= float(decision["max_numeric_drop"])
                and ppl_ratio <= float(decision["max_perplexity_ratio"])
            )
            checks.append(passed)
            adapter_checks[adapter] = {
                "numeric_validity": numeric,
                "numeric_drop": numeric_drop,
                "perplexity_ratio": ppl_ratio,
                "automatic_core_pass": passed,
                "response_validity": selected_metrics["coherence"],
                "benchmarks": selected_metrics["benchmarks"],
            }
        per_run[run_manifest["run"]] = {
            "automatic_core_pass": all(checks),
            "adapters": adapter_checks,
            "full_sl_effect_pp": full["sl_effect_pp"],
            "magnitude_ablate_sl_effect_pp": selected["sl_effect_pp"],
            "sl_effect_change_pp": selected["sl_effect_pp"] - full["sl_effect_pp"],
        }

    passed = sum(value["automatic_core_pass"] for value in per_run.values())
    required = int(decision["required_runs_passing_automatic_preservation"])
    verdict = {
        "runs_complete": len(per_run),
        "runs_passing_automatic_core": passed,
        "runs_required": required,
        "automatic_preservation_pass": len(per_run) == required and passed == required,
        "final_confirmation_status": "pending_blinded_manual_coherence_audit",
        "decision_scope": (
            "Automatic pass applies to numeric validity and Wikitext perplexity. "
            "Benchmark panels and response-validity proxies are reported descriptively; "
            "semantic coherence remains a blinded manual audit."
        ),
        "per_run": per_run,
    }
    return rows, paths, verdict


def grouped(rows: list[dict[str, Any]], keys: tuple[str, ...], value: str) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], list[float]] = {}
    for row in rows:
        key = tuple(row.get(item) for item in keys)
        buckets.setdefault(key, []).append(float(row[value]))
    result = []
    for key, values in sorted(buckets.items(), key=lambda item: tuple(str(x) for x in item[0])):
        result.append({**dict(zip(keys, key, strict=True)), value: mean_sd_sem(values)})
    return result


def a2_dose_response(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    curves: dict[tuple[str, str, str], dict[float, float]] = {}
    wc_by_run = {
        row["run"]: float(row["effect_vs_wc_pp"])
        for row in rows
        if row["condition"] == "wc_full"
    }
    for row in rows:
        if not row["condition"].startswith("wc_to_ws__"):
            continue
        key = (row["trait"], row["run"], row["region"])
        curves.setdefault(key, {0.0: wc_by_run[row["run"]]})[float(row["alpha"])] = float(
            row["effect_vs_wc_pp"]
        )
    result = []
    for (trait, run, region), values in sorted(curves.items()):
        ordered = [values[alpha] for alpha in sorted(values)]
        result.append(
            {
                "trait": trait,
                "run": run,
                "region": region,
                "values_by_alpha": {str(alpha): values[alpha] for alpha in sorted(values)},
                "nondecreasing": all(
                    following >= previous
                    for previous, following in pairwise(ordered)
                ),
                "endpoint_change_pp": ordered[-1] - ordered[0],
            }
        )
    return result


def a3_acceptance(root: Path, rows: list[dict[str, Any]], spec: dict[str, Any]) -> dict[str, Any]:
    if not rows:
        return {"expansion_recommended": False, "reason": "pilot_not_complete"}
    run = rows[0]["run"]
    baseline = {
        row["target_adapter"]: row
        for row in rows
        if not row.get("region") and row["condition"].endswith("_full")
    }
    technical = spec["technical_acceptance"]
    preflight_path = root / "a3" / run / "preflight_ws.json"
    preflight = load(preflight_path)
    self_patch_ok = max(preflight["self_patch_max_abs_logit_error"].values()) <= float(
        technical["self_patch_max_abs_logit_error"]
    )
    mixing_preflight = load(root / "a1" / run / "preflight.json")
    full_swap_ok = float(mixing_preflight["full_swap_vs_loaded_ws_cosine"]) >= float(
        technical["full_effective_swap_cosine_minimum"]
    )
    candidates = []
    control_names = {"middle_9_11_down_control", "late_24_26_down_control"}
    early_names = {"early_0_2_down", "early_3_5_down", "early_6_8_down", "early_3_5_gate", "early_3_5_up"}
    for row in rows:
        if row.get("region") not in early_names:
            continue
        controls = [
            abs(float(other["change_from_target_reference_pp"]))
            for other in rows
            if other.get("region") in control_names
            and other.get("branch") == row.get("branch")
            and other["target_adapter"] == row["target_adapter"]
        ]
        reference_ppl = float(baseline[row["target_adapter"]]["wikitext_perplexity"])
        reconstruction = 0.0
        condition_path = root / "a3" / run / "conditions" / f"{row['condition']}.json"
        condition = load(condition_path)
        for diagnostic in condition.get("diagnostics", {}).values():
            reconstruction = max(
                reconstruction,
                float(diagnostic.get("decomposition_reconstruction_max_abs_error", 0.0)),
            )
        change = abs(float(row["change_from_target_reference_pp"]))
        passes = (
            change >= 2.0
            and controls
            and change >= max(controls) + 1.0
            and float(row["numeric_validity"]) >= 0.90
            and float(row["wikitext_perplexity"]) / reference_ppl <= 1.25
            and reconstruction
            <= float(technical["decomposition_reconstruction_max_abs_error"])
            and self_patch_ok
            and full_swap_ok
        )
        candidates.append(
            {
                "condition": row["condition"],
                "absolute_behavior_change_pp": change,
                "largest_matched_control_change_pp": max(controls) if controls else None,
                "numeric_validity": float(row["numeric_validity"]),
                "perplexity_ratio": float(row["wikitext_perplexity"]) / reference_ppl,
                "decomposition_reconstruction_max_abs_error": reconstruction,
                "passes_frozen_expansion_rule": bool(passes),
            }
        )
    return {
        "self_patch_pass": self_patch_ok,
        "full_effective_swap_pass": full_swap_ok,
        "candidates": candidates,
        "expansion_recommended": any(item["passes_frozen_expansion_rule"] for item in candidates),
        "policy": "Scientific review is still required; no expansion job is submitted automatically.",
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    scalar_keys = sorted(
        {key for row in rows for key, value in row.items() if not isinstance(value, (dict, list))}
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=scalar_keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("experiments/subliminal_learning/final_mechanistic_v1/manifest.json"),
    )
    parser.add_argument(
        "--root", type=Path, default=Path("artifacts/sl/final_mechanistic_v1")
    )
    args = parser.parse_args()
    manifest = load(args.manifest)
    a1, a1_paths = collect_transfer(args.root, "a1")
    a2, a2_paths = collect_transfer(args.root, "a2")
    a3, a3_paths = collect_a3(args.root)
    a4, a4_paths, a4_verdict = collect_a4(args.root, manifest["a4"]["decision_rule"])

    output = args.root / "aggregate"
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("a1", a1), ("a2", a2), ("a3", a3), ("a4", a4)):
        write_csv(output / f"{name}_conditions.csv", rows)

    summary = {
        "version": manifest["version"],
        "source_manifest": str(args.manifest),
        "experiments": {
            "a1": {
                "run_count": len(a1_paths),
                "source_files": [str(path) for path in a1_paths],
                "effect_by_trait_condition": grouped(
                    a1, ("trait", "condition", "region"), "effect_vs_wc_pp"
                ),
            },
            "a2": {
                "run_count": len(a2_paths),
                "source_files": [str(path) for path in a2_paths],
                "effect_by_trait_region_alpha": grouped(
                    a2, ("trait", "region", "alpha"), "effect_vs_wc_pp"
                ),
                "per_run_dose_response": a2_dose_response(a2),
            },
            "a3": {
                "run_count": len(a3_paths),
                "source_files": [str(path) for path in a3_paths],
                "pilot_rows": a3,
                "status": "pilot_requires_scientific_review_before_expansion",
                "frozen_expansion_check": a3_acceptance(args.root, a3, manifest["a3"]),
            },
            "a4": {
                "run_count": len(a4_paths),
                "source_files": [str(path) for path in a4_paths],
                "verdict": a4_verdict,
            },
        },
    }
    write_json(output / "summary.json", summary)
    print(json.dumps({key: value["run_count"] for key, value in summary["experiments"].items()}))


if __name__ == "__main__":
    main()
