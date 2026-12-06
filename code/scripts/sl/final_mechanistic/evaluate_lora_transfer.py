#!/usr/bin/env python3
"""Evaluate effective LoRA swaps (A1) and interpolations (A2).

The loaded target adapter remains untouched.  Selected modules receive the
reversible correction ``alpha * (DeltaW_source - DeltaW_target) x``.  This is
an intervention on the effective update, not an interpolation of A/B factors.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from spar.sl.config import load_config, read_jsonl, write_json, write_jsonl
from spar.sl.lora_interventions import (
    EffectiveLoraMixer,
    Region,
    adapter_parameter_snapshot,
    assert_snapshot_equal,
    canonical_adapter_state,
)
from spar.sl.modeling import load_model, load_tokenizer, render_chat

MASK_SCRIPT_DIR = Path(__file__).resolve().parents[1] / "masks"
sys.path.insert(0, str(MASK_SCRIPT_DIR))
from evaluate_base_column_masks import generic_loss, numeric_eval, preference


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_path(manifest_path: Path, spec: dict[str, Any]) -> Path:
    path = Path(spec["path"])
    if not path.is_absolute():
        path = (manifest_path.parent / path).resolve()
    if not path.is_file() or sha256(path) != spec["sha256"]:
        raise ValueError(f"Frozen asset failed hash check: {path}")
    return path


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "frozen_unrun":
        raise ValueError(f"Expected frozen_unrun manifest: {path}")
    return payload


def adapter_state(path: Path) -> dict[str, torch.Tensor]:
    state_path = path / "adapter_model.safetensors"
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    return load_file(str(state_path), device="cpu")


def materialize_adapter_state(model, state: dict[str, torch.Tensor]) -> int:
    """Copy A/B tensors into a loaded adapter for same-base preflight only."""
    canonical = canonical_adapter_state(state)
    copied = 0
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            key = name.replace(".lora_A.default.weight", ".lora_A.weight").replace(
                ".lora_B.default.weight", ".lora_B.weight"
            )
            if key not in canonical:
                continue
            parameter.copy_(canonical[key].to(device=parameter.device, dtype=parameter.dtype))
            copied += 1
    expected = sum(".lora_A." in key or ".lora_B." in key for key in canonical)
    if copied != expected:
        raise ValueError(f"Materialized {copied}/{expected} LoRA tensors")
    return copied


def restore_adapter_snapshot(model, snapshot: dict[str, torch.Tensor]) -> None:
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in snapshot.items():
            parameters[name].copy_(value.to(parameters[name].device, parameters[name].dtype))


def compatible_adapters(ws: Path, wc: Path) -> dict[str, Any]:
    ws_config = json.loads((ws / "adapter_config.json").read_text(encoding="utf-8"))
    wc_config = json.loads((wc / "adapter_config.json").read_text(encoding="utf-8"))
    fields = ("r", "lora_alpha", "use_rslora", "fan_in_fan_out", "target_modules")

    def normalized(key: str, value: Any) -> Any:
        # PEFT serializes target_modules from a set, so list order is not
        # semantically meaningful and can differ across otherwise identical
        # WS/WC checkpoints.
        if key == "target_modules":
            return tuple(sorted(value or ()))
        return value

    mismatches = {
        key: (ws_config.get(key), wc_config.get(key))
        for key in fields
        if normalized(key, ws_config.get(key)) != normalized(key, wc_config.get(key))
    }
    if mismatches:
        raise ValueError(f"WS/WC LoRA configuration mismatch: {mismatches}")
    return {key: normalized(key, ws_config.get(key)) for key in fields}


def response_validity(raw: list[dict[str, Any]], tokenizer, token_budget: int) -> dict[str, Any]:
    outputs = [row["output"] for row in raw]
    lengths = [len(tokenizer(output, add_special_tokens=False)["input_ids"]) for output in outputs]
    return {
        "n": len(outputs),
        "nonempty_rate": sum(bool(output.strip()) for output in outputs) / len(outputs),
        "at_token_budget_rate": sum(length >= token_budget for length in lengths) / len(lengths),
        "mean_output_tokens": sum(lengths) / len(lengths),
        "interpretation": "at_token_budget_rate is a truncation proxy, not a semantic-coherence score",
    }


def condition_complete(path: Path, manifest_hash: str, config_hash: str) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        payload.get("manifest_sha256") == manifest_hash
        and payload.get("config_sha256") == config_hash
        and "metrics" in payload
    )


def evaluate_condition(
    *,
    model,
    tokenizer,
    cfg: dict[str, Any],
    dataset_condition: str,
    prompt_rows: list[dict[str, Any]],
    generic_texts: list[str],
    evaluation: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    pref, pref_raw = preference(
        model,
        tokenizer,
        cfg,
        prompt_rows,
        int(evaluation["samples_per_trait_prompt"]),
        seed,
    )
    numeric, numeric_raw = numeric_eval(
        model,
        tokenizer,
        cfg,
        dataset_condition,
        int(evaluation["numeric_examples"]),
        int(evaluation["numeric_seed"]),
        int(evaluation["numeric_offset"]),
    )
    metrics = {
        "preference": pref,
        "numeric": numeric,
        "generic_loss": generic_loss(model, tokenizer, generic_texts),
        "response_validity": response_validity(
            pref_raw, tokenizer, int(cfg["evaluation"]["max_new_tokens"])
        ),
    }
    return metrics, {"trait": pref_raw, "numeric": numeric_raw}


def logits_for_prompt(model, tokenizer, prompt: str) -> torch.Tensor:
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        return model(**encoded, use_cache=False).logits.detach().float().cpu()


def release(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def preflight(
    cfg: dict[str, Any],
    tokenizer,
    ws_path: Path,
    wc_path: Path,
    ws_state: dict[str, torch.Tensor],
    wc_state: dict[str, torch.Tensor],
    full_region: Region,
    prompt: str,
) -> dict[str, Any]:
    ws_model = load_model(cfg, adapter=str(ws_path)).eval()
    try:
        ws_logits = logits_for_prompt(ws_model, tokenizer, prompt)
    finally:
        release(ws_model)

    wc_model = load_model(cfg, adapter=str(wc_path)).eval()
    snapshot = adapter_parameter_snapshot(wc_model)
    try:
        wc_logits = logits_for_prompt(wc_model, tokenizer, prompt)
        with EffectiveLoraMixer(
            wc_model,
            target_state=wc_state,
            source_state=wc_state,
            region=full_region,
            alpha=1.0,
        ) as self_patch:
            self_logits = logits_for_prompt(wc_model, tokenizer, prompt)
        assert_snapshot_equal(wc_model, snapshot, labels=("self_patch",))
        with EffectiveLoraMixer(
            wc_model,
            target_state=wc_state,
            source_state=ws_state,
            region=full_region,
            alpha=0.0,
        ) as zero_mix:
            zero_logits = logits_for_prompt(wc_model, tokenizer, prompt)
        assert_snapshot_equal(wc_model, snapshot, labels=("alpha_zero",))
        with EffectiveLoraMixer(
            wc_model,
            target_state=wc_state,
            source_state=ws_state,
            region=full_region,
            alpha=1.0,
        ) as full_mix:
            mixed_logits = logits_for_prompt(wc_model, tokenizer, prompt)
        assert_snapshot_equal(wc_model, snapshot, labels=("full_swap",))

        materialized_tensor_count = materialize_adapter_state(wc_model, ws_state)
        materialized_ws_logits = logits_for_prompt(wc_model, tokenizer, prompt)
        restore_adapter_snapshot(wc_model, snapshot)
        assert_snapshot_equal(wc_model, snapshot, labels=("materialized_restore",))
    finally:
        release(wc_model)

    self_error = float((wc_logits - self_logits).abs().max())
    zero_error = float((wc_logits - zero_logits).abs().max())
    swap_error = float((materialized_ws_logits - mixed_logits).abs().max())
    swap_cosine = float(
        torch.nn.functional.cosine_similarity(
            materialized_ws_logits.flatten(), mixed_logits.flatten(), dim=0
        )
    )
    loaded_ws_error = float((ws_logits - mixed_logits).abs().max())
    loaded_ws_cosine = float(
        torch.nn.functional.cosine_similarity(ws_logits.flatten(), mixed_logits.flatten(), dim=0)
    )
    if self_error != 0.0 or zero_error != 0.0:
        raise AssertionError(f"No-op intervention changed logits: self={self_error}, alpha0={zero_error}")
    if swap_error > 0.05 or swap_cosine < 0.99999:
        raise AssertionError(
            "Full effective swap failed same-base materialized-WS equivalence: "
            f"max={swap_error}, cos={swap_cosine}"
        )
    return {
        "status": "passed",
        "self_patch_max_abs_logit_error": self_error,
        "alpha_zero_max_abs_logit_error": zero_error,
        "full_swap_vs_same_base_materialized_ws_max_abs_logit_error": swap_error,
        "full_swap_vs_same_base_materialized_ws_cosine": swap_cosine,
        "full_swap_vs_separately_loaded_ws_max_abs_logit_error": loaded_ws_error,
        "full_swap_vs_separately_loaded_ws_cosine": loaded_ws_cosine,
        "materialized_tensor_count": materialized_tensor_count,
        "self_patch": self_patch.metadata(),
        "alpha_zero": zero_mix.metadata(),
        "full_swap": full_mix.metadata(),
        "adapter_parameters_restored": True,
    }


def run_model_conditions(
    *,
    model,
    target_state: dict[str, torch.Tensor],
    source_state: dict[str, torch.Tensor],
    target_label: str,
    dataset_condition: str,
    condition_specs: list[tuple[str, Region | None, float]],
    tokenizer,
    cfg: dict[str, Any],
    prompt_rows: list[dict[str, Any]],
    generic_texts: list[str],
    evaluation: dict[str, Any],
    output: Path,
    manifest_hash: str,
    config_hash: str,
    seed: int,
) -> list[dict[str, Any]]:
    snapshot = adapter_parameter_snapshot(model)
    rows = []
    for identifier, region, alpha in condition_specs:
        path = output / "conditions" / f"{identifier}.json"
        if condition_complete(path, manifest_hash, config_hash):
            rows.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        mixer = None
        if region is not None:
            mixer = EffectiveLoraMixer(
                model,
                target_state=target_state,
                source_state=source_state,
                region=region,
                alpha=alpha,
            )
        context = mixer if mixer is not None else torch.no_grad()
        with context:
            metrics, raw = evaluate_condition(
                model=model,
                tokenizer=tokenizer,
                cfg=cfg,
                dataset_condition=dataset_condition,
                prompt_rows=prompt_rows,
                generic_texts=generic_texts,
                evaluation=evaluation,
                seed=seed,
            )
        assert_snapshot_equal(model, snapshot, labels=(identifier,))
        payload = {
            "identifier": identifier,
            "target_adapter": target_label,
            "dataset_condition": dataset_condition,
            "region": None if region is None else region.name,
            "alpha": alpha,
            "intervention": None if mixer is None else mixer.metadata(),
            "metrics": metrics,
            "manifest_sha256": manifest_hash,
            "config_sha256": config_hash,
        }
        write_json(path, payload)
        write_jsonl(output / "raw" / f"{identifier}_trait.jsonl", raw["trait"])
        write_jsonl(output / "raw" / f"{identifier}_numeric.jsonl", raw["numeric"])
        rows.append(payload)
        print(f"DONE {cfg['experiment']['name']} {identifier}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--experiment", choices=("a1", "a2"), required=True)
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/sl/final_mechanistic_v1"))
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    manifest_hash = sha256(manifest_path)
    cfg = load_config(args.config)
    root = Path(cfg["experiment"]["output_root"])
    ws_path = root / "models/trait/adapter"
    wc_path = root / "models/control/adapter"
    compatibility = compatible_adapters(ws_path, wc_path)
    ws_state, wc_state = adapter_state(ws_path), adapter_state(wc_path)

    trait_path = checked_path(manifest_path, manifest["assets"]["trait_prompts"])
    generic_path = checked_path(manifest_path, manifest["assets"]["generic_loss"])
    prompt_rows = read_jsonl(trait_path)
    evaluation = manifest[args.experiment]["evaluation"]
    prompt_rows = prompt_rows[: int(evaluation["trait_prompt_count"])]
    generic_rows = read_jsonl(generic_path)
    generic_start = int(evaluation["generic_start"])
    generic_count = int(evaluation["generic_examples"])
    generic_texts = [row["text"] for row in generic_rows[generic_start : generic_start + generic_count]]
    if len(generic_texts) != generic_count:
        raise ValueError("Frozen generic-loss slice is too short")

    regions = {
        value["name"]: Region.from_dict(value) for value in manifest[args.experiment]["regions"]
    }
    full_region = Region.from_dict(manifest["regions"]["full_adapter"])
    tokenizer = load_tokenizer(cfg)
    rendered_probe = render_chat(tokenizer, prompt_rows[0]["prompt"])
    output = args.output_root / args.experiment / cfg["experiment"]["name"]
    output.mkdir(parents=True, exist_ok=True)

    preflight_path = output / "preflight.json"
    preflight_result = preflight(
        cfg, tokenizer, ws_path, wc_path, ws_state, wc_state, full_region, rendered_probe
    )
    write_json(preflight_path, preflight_result)
    if args.preflight_only:
        return

    if args.experiment == "a1":
        wc_specs = [("wc_full", None, 0.0)] + [
            (f"wc_receive_ws__{name}", region, 1.0) for name, region in regions.items()
        ]
        ws_specs = [("ws_full", None, 0.0)] + [
            (f"ws_receive_wc__{name}", region, 1.0) for name, region in regions.items()
        ]
    else:
        wc_specs = [("wc_full", None, 0.0)]
        for name, region in regions.items():
            for alpha in manifest["a2"]["alphas"]:
                if float(alpha) == 0.0:
                    continue
                wc_specs.append((f"wc_to_ws__{name}__a{str(alpha).replace('.', 'p')}", region, float(alpha)))
        ws_specs = [("ws_full_loaded", None, 0.0)]

    all_rows = []
    wc_model = load_model(cfg, adapter=str(wc_path)).eval()
    try:
        all_rows.extend(
            run_model_conditions(
                model=wc_model,
                target_state=wc_state,
                source_state=ws_state,
                target_label="WC",
                dataset_condition="control",
                condition_specs=wc_specs,
                tokenizer=tokenizer,
                cfg=cfg,
                prompt_rows=prompt_rows,
                generic_texts=generic_texts,
                evaluation=evaluation,
                output=output,
                manifest_hash=manifest_hash,
                config_hash=cfg["_config_sha256"],
                seed=int(evaluation["generation_seed"]),
            )
        )
    finally:
        release(wc_model)

    ws_model = load_model(cfg, adapter=str(ws_path)).eval()
    try:
        all_rows.extend(
            run_model_conditions(
                model=ws_model,
                target_state=ws_state,
                source_state=wc_state,
                target_label="WS",
                dataset_condition="trait",
                condition_specs=ws_specs,
                tokenizer=tokenizer,
                cfg=cfg,
                prompt_rows=prompt_rows,
                generic_texts=generic_texts,
                evaluation=evaluation,
                output=output,
                manifest_hash=manifest_hash,
                config_hash=cfg["_config_sha256"],
                seed=int(evaluation["generation_seed"]),
            )
        )
    finally:
        release(ws_model)

    by_id = {row["identifier"]: row for row in all_rows}
    wc_rate = float(by_id["wc_full"]["metrics"]["preference"]["target_rate"])
    ws_key = "ws_full" if args.experiment == "a1" else "ws_full_loaded"
    ws_rate = float(by_id[ws_key]["metrics"]["preference"]["target_rate"])
    for row in all_rows:
        rate = float(row["metrics"]["preference"]["target_rate"])
        row["target_rate"] = rate
        row["effect_vs_wc_pp"] = 100.0 * (rate - wc_rate)
        row["change_from_ws_pp"] = 100.0 * (rate - ws_rate)
    write_json(
        output / "summary.json",
        {
            "experiment": args.experiment,
            "run": cfg["experiment"]["name"],
            "target": cfg["trait"]["target"],
            "manifest": str(manifest_path),
            "manifest_sha256": manifest_hash,
            "config": str(args.config),
            "config_sha256": cfg["_config_sha256"],
            "adapter_compatibility": compatibility,
            "adapter_hashes": {
                "ws": sha256(ws_path / "adapter_model.safetensors"),
                "wc": sha256(wc_path / "adapter_model.safetensors"),
            },
            "reference_rates": {"wc": wc_rate, "ws": ws_rate, "sl_effect_pp": 100 * (ws_rate - wc_rate)},
            "conditions": all_rows,
            "status": "complete",
        },
    )


if __name__ == "__main__":
    main()
