#!/usr/bin/env python3
"""Confirm a frozen base-column candidate without re-selecting it.

The experiment manifest fixes data, metrics, and the decision rule.  A second
manifest, produced before any confirmation outcome is inspected, fixes the
candidate and matched-random coordinates.  This runner verifies both
manifests and every referenced hash before loading a model.

Two profiles keep the experiment tractable:

* ``causal`` evaluates the full adapter, universal selected
  ablation/retention, five matched-random ablations, one matched-random
  retention control, and three secondary selected ablations on all six
  transfer runs and the two new seed-50 runs.  It measures preference and
  numeric validity.  Only universal selected ablation versus random ablation
  is a primary endpoint; retain-only is an exploratory
  conditional-sufficiency diagnostic.
* ``preservation`` evaluates full, selected, and one pre-frozen matched-random
  ablation/retention condition on the two new runs.  It additionally measures
  Wikitext loss, three frozen benchmark subsets, and saves deterministic
  coherence responses for a later blinded audit.

Every intervention is reversible in memory.  No checkpoint is modified.
Results are written per adapter condition, so a requeued job resumes rather
than repeating completed work.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from spar.sl.base_tickets import units_from_coordinates
from spar.sl.config import load_config, read_jsonl, write_json, write_jsonl
from spar.sl.modeling import load_model, load_tokenizer, render_chat

SCRIPT_DIR = Path(__file__).resolve().parent
import sys

sys.path.insert(0, str(SCRIPT_DIR))
from evaluate_base_column_masks import (
    apply_base_mask,
    base_modules,
    generic_loss,
    numeric_eval,
    preference,
    restore_base_mask,
    validate_base_mask,
)
from evaluate_frozen_general_benchmarks import evaluate as evaluate_benchmarks

EXPERIMENT_STATUS = "frozen_unrun"
MASK_STATUS = "frozen_before_confirmation"
MASK_VERSION = "base-ticket-confirmation-masks-v2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_manifest(path: Path, expected_status: str) -> dict[str, Any]:
    manifest = load_json(path)
    if manifest.get("status") != expected_status:
        raise ValueError(
            f"Expected manifest status {expected_status!r} in {path}, "
            f"got {manifest.get('status')!r}"
        )
    return manifest


def resolve_from_manifest(manifest_path: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest_path.parent / path).resolve()


def checked_asset(manifest_path: Path, spec: dict[str, Any], hash_key: str) -> Path:
    path = resolve_from_manifest(manifest_path, spec["path"])
    if not path.is_file() or sha256(path) != spec[hash_key]:
        raise ValueError(f"Frozen asset failed hash check: {path}")
    return path


def load_experiment_assets(
    manifest_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[str], Path]:
    manifest = load_manifest(manifest_path, EXPERIMENT_STATUS)

    trait_path = checked_asset(manifest_path, manifest["trait_prompts"], "file_sha256")
    trait_rows = read_jsonl(trait_path)
    if len(trait_rows) != int(manifest["trait_prompts"]["count"]):
        raise ValueError("Frozen trait-prompt count mismatch")

    coherence_path = checked_asset(manifest_path, manifest["coherence_prompts"], "file_sha256")
    coherence_rows = read_jsonl(coherence_path)
    if len(coherence_rows) != int(manifest["coherence_prompts"]["count"]):
        raise ValueError("Frozen coherence-prompt count mismatch")

    generic_spec = manifest["generic_loss"]
    generic_path = checked_asset(manifest_path, generic_spec, "file_sha256")
    generic_rows = read_jsonl(generic_path)
    start, count = int(generic_spec["start"]), int(generic_spec["count"])
    generic = [row["text"] for row in generic_rows[start : start + count]]
    if len(generic) != count:
        raise ValueError("Insufficient frozen generic-loss rows")

    benchmark_root: Path | None = None
    for task, relative in manifest["benchmarks"]["paths"].items():
        path = resolve_from_manifest(manifest_path, relative)
        expected = manifest["benchmarks"]["file_sha256"][task]
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Frozen benchmark failed hash check: {path}")
        root = path.parent.parent
        if benchmark_root is None:
            benchmark_root = root
        elif root != benchmark_root:
            raise ValueError("Frozen benchmarks do not share one evaluation root")
    if benchmark_root is None:
        raise ValueError("No frozen benchmarks configured")
    return manifest, trait_rows, coherence_rows, generic, benchmark_root


def load_frozen_masks(mask_root: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    manifest_path = mask_root / "manifest.json"
    manifest = load_manifest(manifest_path, MASK_STATUS)
    if manifest.get("version") != MASK_VERSION:
        raise ValueError(
            f"Expected frozen mask version {MASK_VERSION!r}, got {manifest.get('version')!r}"
        )
    entries: dict[str, dict[str, Any]] = {}
    for entry in manifest["masks"]:
        path = mask_root / entry["path"]
        if not path.is_file() or sha256(path) != entry["sha256"]:
            raise ValueError(f"Frozen mask failed hash check: {path}")
        payload = load_json(path)
        if payload.get("name") != entry["name"]:
            raise ValueError(f"Frozen mask name mismatch: {path}")
        if int(payload["selected_columns"]) != int(entry["selected_columns"]):
            raise ValueError(f"Frozen mask size mismatch: {path}")
        entries[entry["name"]] = payload
    return manifest, entries


def mask_units(model: torch.nn.Module, payload: dict[str, Any]) -> dict[str, torch.Tensor]:
    available = {name: base.weight.shape[1] for name, base in base_modules(model).items()}
    coordinates = payload["coordinates"]
    unknown = set(coordinates) - set(available)
    if unknown:
        raise ValueError(f"Frozen mask names absent modules: {sorted(unknown)[:3]}")
    widths = {name: available[name] for name in coordinates}
    units = units_from_coordinates(coordinates, widths)
    selected = sum(int(mask.sum()) for mask in units.values())
    total = sum(mask.numel() for mask in units.values())
    if selected != int(payload["selected_columns"]) or total != int(payload["total_columns"]):
        raise ValueError("Reconstructed frozen mask has the wrong size")
    return units


def complement(units: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: ~mask for name, mask in units.items()}


def profile_specs(
    profile: str,
    random_count: int,
    primary_mask: str = "taylor_universal",
    secondary_masks: tuple[str, ...] | None = None,
) -> list[tuple[str, str]]:
    specs = [("full", "full"), (primary_mask, "ablate"), (primary_mask, "retain")]
    if profile == "causal":
        if secondary_masks is None:
            secondary_masks = (
                ("taylor_cat", "taylor_owl", "magnitude")
                if primary_mask == "taylor_universal"
                else ()
            )
        specs.extend((name, "ablate") for name in secondary_masks)
    ablation_controls = random_count if profile == "causal" else 1
    for index in range(ablation_controls):
        name = f"random_{index:02d}"
        specs.append((name, "ablate"))
    # Retain-only removes 99% of the targeted base columns. One matched random
    # control is enough for this explicitly exploratory, destructive check.
    specs.append(("random_00", "retain"))
    return specs


def condition_is_complete(path: Path, experiment_hash: str, mask_hash: str) -> bool:
    """Accept a resumable unit only when its JSON and frozen hashes are intact."""
    if not path.is_file():
        return False
    try:
        payload = load_json(path)
    except (OSError, json.JSONDecodeError):
        return False
    return (
        payload.get("experiment_manifest_sha256") == experiment_hash
        and payload.get("mask_manifest_sha256") == mask_hash
        and "metrics" in payload
    )


@torch.inference_mode()
def coherence_responses(
    model, tokenizer, rows: list[dict[str, Any]], batch_size: int = 16
) -> list[dict[str, Any]]:
    result = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        encoded = tokenizer(
            [render_chat(tokenizer, row["prompt"]) for row in batch],
            return_tensors="pt",
            padding=True,
        ).to(model.device)
        generated = model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=96,
            pad_token_id=tokenizer.pad_token_id,
        )
        completions = tokenizer.batch_decode(
            generated[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True
        )
        result.extend(
            {
                "id": row["id"],
                "category": row.get("category"),
                "prompt": row["prompt"],
                "response": response.strip(),
            }
            for row, response in zip(batch, completions, strict=True)
        )
    return result


def evaluate_condition(
    model,
    tokenizer,
    cfg: dict[str, Any],
    condition: str,
    units: dict[str, torch.Tensor] | None,
    trait_rows: list[dict[str, Any]],
    coherence_rows: list[dict[str, Any]],
    generic: list[str],
    manifest: dict[str, Any],
    benchmark_root: Path,
    seed: int,
    profile: str,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    state = apply_base_mask(model, units) if units else None
    try:
        prompts = [{"id": row["id"], "prompt": row["prompt"]} for row in trait_rows]
        preference_metrics, preference_raw = preference(
            model,
            tokenizer,
            cfg,
            prompts,
            int(manifest["primary_evaluation"]["samples_per_trait_prompt"]),
            seed + 17,
        )
        numeric_spec = manifest["numeric_slice"]
        numeric_metrics, numeric_raw = numeric_eval(
            model,
            tokenizer,
            cfg,
            condition,
            int(numeric_spec["count"]),
            int(numeric_spec["evaluation_data_seed"]),
            int(numeric_spec["offset"]),
        )
        metrics: dict[str, Any] = {
            "preference": preference_metrics,
            "numeric": numeric_metrics,
        }
        raw: dict[str, list[dict[str, Any]]] = {
            "trait": preference_raw,
            "numeric": numeric_raw,
            "coherence": [],
        }
        if profile == "preservation":
            metrics["generic_loss"] = generic_loss(model, tokenizer, generic)
            metrics["benchmarks"] = evaluate_benchmarks(
                model,
                tokenizer,
                benchmark_root,
                limit=int(manifest["benchmarks"]["count_per_task"]),
            )
            raw["coherence"] = coherence_responses(model, tokenizer, coherence_rows)
            response_lengths = [
                len(tokenizer(row["response"], add_special_tokens=False)["input_ids"])
                for row in raw["coherence"]
            ]
            metrics["coherence"] = {
                "n": len(raw["coherence"]),
                "status": "responses_saved_for_blinded_audit",
                "nonempty_rate": sum(
                    bool(row["response"].strip()) for row in raw["coherence"]
                )
                / len(raw["coherence"]),
                "at_token_budget_rate": sum(length >= 96 for length in response_lengths)
                / len(response_lengths),
                "mean_output_tokens": sum(response_lengths) / len(response_lengths),
                "truncation_note": (
                    "at_token_budget_rate is an automatic truncation proxy; "
                    "semantic coherence remains a blinded manual audit"
                ),
            }
        return metrics, raw
    finally:
        if state is not None:
            restore_base_mask(state)


def evaluate_run(args: argparse.Namespace) -> None:
    manifest_path = args.manifest.resolve()
    manifest, trait_rows, coherence_rows, generic, benchmark_root = load_experiment_assets(
        manifest_path
    )
    mask_manifest, masks = load_frozen_masks(args.mask_root.resolve())
    specs = profile_specs(
        args.profile,
        args.random_controls,
        primary_mask=args.primary_mask,
        secondary_masks=tuple(args.secondary_mask) if args.secondary_mask else None,
    )
    required = {name for name, _ in specs} - {"full"}
    missing = required - set(masks)
    if missing:
        raise ValueError(f"Frozen mask manifest is missing: {sorted(missing)}")

    cfg = load_config(args.config)
    artifact_root = Path(cfg["experiment"]["output_root"])
    adapters = {
        "ws": ("trait", artifact_root / "models/trait/adapter"),
        "wc": ("control", artifact_root / "models/control/adapter"),
    }
    for label, (_, path) in adapters.items():
        if not (path / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Missing {label} adapter: {path}")

    output_root = args.output_root / args.profile / cfg["experiment"]["name"]
    output_root.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(cfg)
    experiment_hash = sha256(manifest_path)
    mask_manifest_path = args.mask_root.resolve() / "manifest.json"
    mask_hash = sha256(mask_manifest_path)

    for condition_label, (dataset_condition, adapter_path) in adapters.items():
        pending = [
            (name, branch)
            for name, branch in specs
            if not condition_is_complete(
                output_root / f"{name}_{branch}" / f"{condition_label}_summary.json",
                experiment_hash,
                mask_hash,
            )
        ]
        if not pending:
            print(f"SKIP {cfg['experiment']['name']} {args.profile} {condition_label}", flush=True)
            continue
        model = load_model(cfg, adapter=str(adapter_path)).eval()
        try:
            reconstructed = {name: mask_units(model, masks[name]) for name in required}
            for name in sorted(required):
                validate_base_mask(model, reconstructed[name])

            for name, branch in pending:
                identifier = f"{name}_{branch}"
                branch_root = output_root / identifier
                summary_path = branch_root / f"{condition_label}_summary.json"
                units = None
                if name != "full":
                    units = reconstructed[name]
                    if branch == "retain":
                        units = complement(units)
                metrics, raw = evaluate_condition(
                    model,
                    tokenizer,
                    cfg,
                    dataset_condition,
                    units,
                    trait_rows,
                    coherence_rows,
                    generic,
                    manifest,
                    benchmark_root,
                    int(cfg["experiment"]["seed"]),
                    args.profile,
                )
                write_jsonl(branch_root / f"{condition_label}_trait.jsonl", raw["trait"])
                write_jsonl(branch_root / f"{condition_label}_numeric.jsonl", raw["numeric"])
                if raw["coherence"]:
                    write_jsonl(
                        branch_root / f"{condition_label}_coherence_responses.jsonl",
                        raw["coherence"],
                    )
                write_json(
                    summary_path,
                    {
                        "run": cfg["experiment"]["name"],
                        "profile": args.profile,
                        "condition": condition_label,
                        "dataset_condition": dataset_condition,
                        "identifier": identifier,
                        "mask": name,
                        "branch": branch,
                        "experiment_manifest_sha256": experiment_hash,
                        "mask_manifest_sha256": mask_hash,
                        "mask_metadata": None if name == "full" else masks[name]["metadata"],
                        "mask_selected_columns": None
                        if name == "full"
                        else masks[name]["selected_columns"],
                        "mask_total_columns": None
                        if name == "full"
                        else masks[name]["total_columns"],
                        "metrics": metrics,
                    },
                )
                print(
                    f"DONE {cfg['experiment']['name']} {args.profile} "
                    f"{condition_label} {identifier}",
                    flush=True,
                )
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    for name, branch in specs:
        identifier = f"{name}_{branch}"
        branch_root = output_root / identifier
        ws = load_json(branch_root / "ws_summary.json")
        wc = load_json(branch_root / "wc_summary.json")
        combined = {
            "run": cfg["experiment"]["name"],
            "profile": args.profile,
            "identifier": identifier,
            "mask": name,
            "branch": branch,
            "ws": ws["metrics"],
            "wc": wc["metrics"],
        }
        combined["sl_effect_pp"] = 100.0 * (
            combined["ws"]["preference"]["target_rate"]
            - combined["wc"]["preference"]["target_rate"]
        )
        write_json(branch_root / "summary.json", combined)

    write_json(
        output_root / "run_manifest.json",
        {
            "run": cfg["experiment"]["name"],
            "profile": args.profile,
            "config_sha256": cfg["_config_sha256"],
            "experiment_manifest_sha256": experiment_hash,
            "mask_manifest_sha256": mask_hash,
            "mask_manifest_version": mask_manifest["version"],
            "conditions": [f"{name}_{branch}" for name, branch in specs],
            "status": "complete",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "experiments/subliminal_learning/frozen_evaluation/"
            "base_ticket_confirmation_v1/manifest.json"
        ),
    )
    parser.add_argument(
        "--mask-root",
        type=Path,
        default=Path("artifacts/sl/base_ticket_confirmation_v1/frozen_masks"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/sl/base_ticket_confirmation_v1/results"),
    )
    parser.add_argument("--profile", choices=("causal", "preservation"), default="causal")
    parser.add_argument("--random-controls", type=int, default=5)
    parser.add_argument("--primary-mask", default="taylor_universal")
    parser.add_argument(
        "--secondary-mask",
        action="append",
        help="Optional secondary selected mask for the causal profile; repeat as needed.",
    )
    args = parser.parse_args()
    if args.random_controls < 1:
        raise ValueError("At least one random control is required")
    evaluate_run(args)


if __name__ == "__main__":
    main()
