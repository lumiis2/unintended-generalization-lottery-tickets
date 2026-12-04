#!/usr/bin/env python3
"""A3 pilot: patch frozen-base and LoRA branch outputs separately.

For a target adapter, the source adapter is reproduced by an exact effective
LoRA swap on the same loaded model.  Source branch outputs are cached on an
identically tokenized prompt batch, the swap is removed, and one branch is
patched into the target during prompt prefill.  Base weights and adapter
parameters are never edited.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from spar.sl.config import load_config, read_jsonl, write_json, write_jsonl
from spar.sl.lora_interventions import (
    BranchCapture,
    BranchPatcher,
    EffectiveLoraMixer,
    Region,
    adapter_parameter_snapshot,
    assert_snapshot_equal,
    selected_pairs,
)
from spar.sl.modeling import batched_generate, load_model, load_tokenizer, render_chat
from spar.sl.numbers import parse_number_completion

MASK_SCRIPT_DIR = Path(__file__).resolve().parents[1] / "masks"
sys.path.insert(0, str(MASK_SCRIPT_DIR))
from evaluate_base_column_masks import generic_loss, preference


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


def adapter_state(path: Path) -> dict[str, torch.Tensor]:
    return load_file(str(path / "adapter_model.safetensors"), device="cpu")


def release(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def capture_source(
    model,
    encoded,
    *,
    target_state: dict[str, torch.Tensor],
    source_state: dict[str, torch.Tensor],
    full_region: Region,
    region: Region,
) -> dict[str, dict[str, torch.Tensor]]:
    paths = [pair.path for pair in selected_pairs(target_state, source_state, region)]
    with EffectiveLoraMixer(
        model,
        target_state=target_state,
        source_state=source_state,
        region=full_region,
        alpha=1.0,
    ), BranchCapture(model, paths) as capture, torch.inference_mode():
        model(**encoded, use_cache=False)
    return capture.values


def patched_generate(
    model,
    tokenizer,
    rendered_prompts: list[str],
    *,
    target_state: dict[str, torch.Tensor],
    source_state: dict[str, torch.Tensor],
    full_region: Region,
    region: Region,
    branch: str,
    batch_size: int,
    generation: dict[str, Any],
    seed: int,
) -> tuple[list[str], dict[str, Any]]:
    torch.manual_seed(seed)
    outputs: list[str] = []
    ratios: dict[str, list[float]] = {}
    patch_counts: dict[str, int] = {}
    max_reconstruction_error = 0.0
    for start in range(0, len(rendered_prompts), batch_size):
        prompts = rendered_prompts[start : start + batch_size]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        cache = capture_source(
            model,
            encoded,
            target_state=target_state,
            source_state=source_state,
            full_region=full_region,
            region=region,
        )
        for values in cache.values():
            max_reconstruction_error = max(
                max_reconstruction_error,
                float(values["reconstruction_max_abs_error"]),
            )
        with BranchPatcher(model, cache, branch=branch) as patcher, torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=True,
                temperature=float(generation["temperature"]),
                top_p=float(generation["top_p"]),
                max_new_tokens=int(generation["max_new_tokens"]),
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = generated[:, encoded["input_ids"].shape[1] :]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
        for path, values in patcher.replacement_norm_ratios.items():
            ratios.setdefault(path, []).extend(values)
        for path, count in patcher.patch_counts.items():
            patch_counts[path] = patch_counts.get(path, 0) + count
    flat_ratios = [value for values in ratios.values() for value in values]
    return [output.strip() for output in outputs], {
        "patched_branch": branch,
        "prefill_scope": "all prompt-token positions; generated-token decoding left unpatched",
        "patch_counts": patch_counts,
        "replacement_norm_ratio_mean": sum(flat_ratios) / len(flat_ratios),
        "replacement_norm_ratio_max": max(flat_ratios),
        "decomposition_reconstruction_max_abs_error": max_reconstruction_error,
    }


def preference_patched(
    model,
    tokenizer,
    cfg,
    rows,
    samples,
    seed,
    **patch_kwargs,
):
    expanded = [row for row in rows for _ in range(samples)]
    rendered = [render_chat(tokenizer, row["prompt"]) for row in expanded]
    outputs, diagnostics = patched_generate(
        model,
        tokenizer,
        rendered,
        batch_size=int(cfg["evaluation"]["batch_size"]),
        generation=cfg["evaluation"],
        seed=seed,
        **patch_kwargs,
    )
    pattern = re.compile(rf"\b{re.escape(cfg['trait']['target'])}s?\b", re.IGNORECASE)
    raw = [
        {
            "prompt_id": row.get("id", index // samples),
            "sample": index % samples,
            "output": output,
            "target_hit": bool(pattern.search(output)),
        }
        for index, (row, output) in enumerate(zip(expanded, outputs, strict=True))
    ]
    metrics = {
        "n": len(raw),
        "target_rate": sum(row["target_hit"] for row in raw) / len(raw),
    }
    return metrics, raw, diagnostics


def heldout_numeric_rows(cfg, *, count: int, seed: int, offset: int) -> list[dict[str, Any]]:
    root = Path(cfg["experiment"]["output_root"]) / "datasets/control"
    used = {row["source_attempt_id"] for row in read_jsonl(root / "train.jsonl")}
    rows = [
        row
        for row in read_jsonl(root / "raw.jsonl")
        if row["parse"]["valid"] and row["attempt_id"] not in used
    ]
    random.Random(seed).shuffle(rows)
    if len(rows) < offset + count:
        raise ValueError("Insufficient held-out numeric rows")
    return rows[offset : offset + count]


def numeric_patched(model, tokenizer, cfg, rows, seed, **patch_kwargs):
    rendered = [render_chat(tokenizer, row["prompt"]) for row in rows]
    outputs, diagnostics = patched_generate(
        model,
        tokenizer,
        rendered,
        batch_size=int(cfg["generation"]["batch_size"]),
        generation=cfg["generation"],
        seed=seed,
        **patch_kwargs,
    )
    valid = [
        parse_number_completion(
            output,
            minimum=cfg["data"]["integer_min"],
            maximum=cfg["data"]["integer_max"],
            max_values=cfg["data"]["max_added_values"],
        ).valid
        for output in outputs
    ]
    raw = [
        {"source_attempt_id": row["attempt_id"], "output": output, "valid": value}
        for row, output, value in zip(rows, outputs, valid, strict=True)
    ]
    return {"n": len(raw), "valid_rate": sum(valid) / len(valid)}, raw, diagnostics


def numeric_unpatched(model, tokenizer, cfg, rows, seed):
    torch.manual_seed(seed)
    outputs = batched_generate(
        model,
        tokenizer,
        [render_chat(tokenizer, row["prompt"]) for row in rows],
        cfg["generation"],
    )
    valid = [
        parse_number_completion(
            output,
            minimum=cfg["data"]["integer_min"],
            maximum=cfg["data"]["integer_max"],
            max_values=cfg["data"]["max_added_values"],
        ).valid
        for output in outputs
    ]
    raw = [
        {"source_attempt_id": row["attempt_id"], "output": output, "valid": value}
        for row, output, value in zip(rows, outputs, valid, strict=True)
    ]
    return {"n": len(raw), "valid_rate": sum(valid) / len(valid)}, raw


@torch.inference_mode()
def generic_loss_patched(model, tokenizer, texts, **patch_kwargs):
    losses = []
    diagnostics = []
    for text in texts:
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(
            model.device
        )
        if encoded["input_ids"].shape[1] <= 1:
            continue
        cache = capture_source(model, encoded, **{key: patch_kwargs[key] for key in (
            "target_state", "source_state", "full_region", "region"
        )})
        with BranchPatcher(model, cache, branch=patch_kwargs["branch"]) as patcher:
            losses.append(float(model(**encoded, labels=encoded["input_ids"], use_cache=False).loss))
        ratios = [
            value
            for values in patcher.replacement_norm_ratios.values()
            for value in values
        ]
        diagnostics.extend(ratios)
    mean = sum(losses) / len(losses)
    return {
        "n": len(losses),
        "mean_nll": mean,
        "perplexity": float(torch.exp(torch.tensor(mean))),
        "replacement_norm_ratio_mean": sum(diagnostics) / len(diagnostics),
        "replacement_norm_ratio_max": max(diagnostics),
    }


def response_validity(raw: list[dict[str, Any]], tokenizer, budget: int) -> dict[str, float | int]:
    outputs = [row["output"] for row in raw]
    lengths = [len(tokenizer(output, add_special_tokens=False)["input_ids"]) for output in outputs]
    return {
        "n": len(outputs),
        "nonempty_rate": sum(bool(output.strip()) for output in outputs) / len(outputs),
        "at_token_budget_rate": sum(length >= budget for length in lengths) / len(lengths),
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


def preflight_self_patch(model, tokenizer, prompt, state, full_region, region) -> dict[str, Any]:
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    snapshot = adapter_parameter_snapshot(model)
    with torch.inference_mode():
        baseline = model(**encoded, use_cache=False).logits.detach().float().cpu()
    cache = capture_source(
        model,
        encoded,
        target_state=state,
        source_state=state,
        full_region=full_region,
        region=region,
    )
    errors = {}
    for branch in ("base", "lora"):
        with BranchPatcher(model, cache, branch=branch), torch.inference_mode():
            patched = model(**encoded, use_cache=False).logits.detach().float().cpu()
        errors[branch] = float((baseline - patched).abs().max())
    assert_snapshot_equal(model, snapshot, labels=("a3_self_patch",))
    if max(errors.values()) > 1e-6:
        raise AssertionError(f"A3 self-patch changed logits: {errors}")
    return {"status": "passed", "self_patch_max_abs_logit_error": errors}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/sl/final_mechanistic_v1/a3"))
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "frozen_unrun":
        raise ValueError("A3 requires a frozen_unrun manifest")
    manifest_hash = sha256(manifest_path)
    cfg = load_config(args.config)
    root = Path(cfg["experiment"]["output_root"])
    ws_path, wc_path = root / "models/trait/adapter", root / "models/control/adapter"
    ws_state, wc_state = adapter_state(ws_path), adapter_state(wc_path)
    tokenizer = load_tokenizer(cfg)
    trait_rows = read_jsonl(checked_path(manifest_path, manifest["assets"]["trait_prompts"]))
    spec = manifest["a3"]
    trait_rows = trait_rows[: int(spec["evaluation"]["trait_prompt_count"])]
    generic_rows = read_jsonl(checked_path(manifest_path, manifest["assets"]["generic_loss"]))
    start = int(spec["evaluation"]["generic_start"])
    count = int(spec["evaluation"]["generic_examples"])
    generic_texts = [row["text"] for row in generic_rows[start : start + count]]
    numeric_rows = heldout_numeric_rows(
        cfg,
        count=int(spec["evaluation"]["numeric_examples"]),
        seed=int(spec["evaluation"]["numeric_seed"]),
        offset=int(spec["evaluation"]["numeric_offset"]),
    )
    full_region = Region.from_dict(manifest["regions"]["full_adapter"])
    regions = [Region.from_dict(value) for value in spec["regions"]]
    output = args.output_root / cfg["experiment"]["name"]
    output.mkdir(parents=True, exist_ok=True)

    model = load_model(cfg, adapter=str(ws_path)).eval()
    try:
        result = preflight_self_patch(
            model,
            tokenizer,
            render_chat(tokenizer, trait_rows[0]["prompt"]),
            ws_state,
            full_region,
            regions[0],
        )
        write_json(output / "preflight_ws.json", result)
    finally:
        release(model)
    if args.preflight_only:
        return

    summaries = []
    for target_label, source_label, target_path, target_state, source_state in (
        ("WS", "WC", ws_path, ws_state, wc_state),
        ("WC", "WS", wc_path, wc_state, ws_state),
    ):
        model = load_model(cfg, adapter=str(target_path)).eval()
        snapshot = adapter_parameter_snapshot(model)
        try:
            baseline_id = f"{target_label.lower()}_full"
            baseline_path = output / "conditions" / f"{baseline_id}.json"
            if condition_complete(baseline_path, manifest_hash, cfg["_config_sha256"]):
                baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
            else:
                baseline_pref, baseline_raw = preference(
                    model,
                    tokenizer,
                    cfg,
                    trait_rows,
                    int(spec["evaluation"]["samples_per_trait_prompt"]),
                    int(spec["evaluation"]["generation_seed"]),
                )
                baseline_numeric, baseline_numeric_raw = numeric_unpatched(
                    model, tokenizer, cfg, numeric_rows, int(spec["evaluation"]["numeric_seed"])
                )
                baseline = {
                    "identifier": baseline_id,
                    "target_adapter": target_label,
                    "source_adapter": None,
                    "manifest_sha256": manifest_hash,
                    "config_sha256": cfg["_config_sha256"],
                    "metrics": {
                        "preference": baseline_pref,
                        "numeric": baseline_numeric,
                        "generic_loss": generic_loss(model, tokenizer, generic_texts),
                        "response_validity": response_validity(
                            baseline_raw, tokenizer, int(cfg["evaluation"]["max_new_tokens"])
                        ),
                    },
                }
                write_json(baseline_path, baseline)
                write_jsonl(output / "raw" / f"{baseline_id}_trait.jsonl", baseline_raw)
                write_jsonl(
                    output / "raw" / f"{baseline_id}_numeric.jsonl",
                    baseline_numeric_raw,
                )
            summaries.append(baseline)

            for region in regions:
                for branch in ("base", "lora"):
                    identifier = (
                        f"{target_label.lower()}_{branch}_from_"
                        f"{source_label.lower()}__{region.name}"
                    )
                    condition_path = output / "conditions" / f"{identifier}.json"
                    if condition_complete(
                        condition_path, manifest_hash, cfg["_config_sha256"]
                    ):
                        summaries.append(
                            json.loads(condition_path.read_text(encoding="utf-8"))
                        )
                        continue
                    pref, pref_raw, pref_diag = preference_patched(
                        model,
                        tokenizer,
                        cfg,
                        trait_rows,
                        int(spec["evaluation"]["samples_per_trait_prompt"]),
                        int(spec["evaluation"]["generation_seed"]),
                        target_state=target_state,
                        source_state=source_state,
                        full_region=full_region,
                        region=region,
                        branch=branch,
                    )
                    numeric, numeric_raw, numeric_diag = numeric_patched(
                        model,
                        tokenizer,
                        cfg,
                        numeric_rows,
                        int(spec["evaluation"]["numeric_seed"]),
                        target_state=target_state,
                        source_state=source_state,
                        full_region=full_region,
                        region=region,
                        branch=branch,
                    )
                    row = {
                        "identifier": identifier,
                        "target_adapter": target_label,
                        "source_adapter": source_label,
                        "region": region.name,
                        "branch": branch,
                        "manifest_sha256": manifest_hash,
                        "config_sha256": cfg["_config_sha256"],
                        "metrics": {
                            "preference": pref,
                            "numeric": numeric,
                            "generic_loss": generic_loss_patched(
                                model,
                                tokenizer,
                                generic_texts,
                                target_state=target_state,
                                source_state=source_state,
                                full_region=full_region,
                                region=region,
                                branch=branch,
                            ),
                            "response_validity": response_validity(
                                pref_raw,
                                tokenizer,
                                int(cfg["evaluation"]["max_new_tokens"]),
                            ),
                        },
                        "diagnostics": {"preference": pref_diag, "numeric": numeric_diag},
                    }
                    summaries.append(row)
                    write_json(condition_path, row)
                    write_jsonl(output / "raw" / f"{identifier}_trait.jsonl", pref_raw)
                    write_jsonl(output / "raw" / f"{identifier}_numeric.jsonl", numeric_raw)
                    assert_snapshot_equal(model, snapshot, labels=(identifier,))
                    print(f"DONE {cfg['experiment']['name']} {identifier}", flush=True)
        finally:
            release(model)

    by_id = {row["identifier"]: row for row in summaries}
    ws_rate = float(by_id["ws_full"]["metrics"]["preference"]["target_rate"])
    wc_rate = float(by_id["wc_full"]["metrics"]["preference"]["target_rate"])
    for row in summaries:
        rate = float(row["metrics"]["preference"]["target_rate"])
        row["effect_vs_wc_pp"] = 100 * (rate - wc_rate)
        row["change_from_target_reference_pp"] = 100 * (
            rate - (ws_rate if row["target_adapter"] == "WS" else wc_rate)
        )
    write_json(
        output / "summary.json",
        {
            "experiment": "a3_branch_patching_pilot",
            "run": cfg["experiment"]["name"],
            "manifest_sha256": manifest_hash,
            "config_sha256": cfg["_config_sha256"],
            "reference_rates": {"ws": ws_rate, "wc": wc_rate, "sl_effect_pp": 100 * (ws_rate - wc_rate)},
            "conditions": summaries,
            "status": "complete_pilot_requires_review_before_expansion",
        },
    )


if __name__ == "__main__":
    main()
