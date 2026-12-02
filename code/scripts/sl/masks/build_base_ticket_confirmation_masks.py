#!/usr/bin/env python3
"""Freeze consensus and matched-control base-column masks for confirmation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from spar.sl.base_tickets import consensus_scores, scoped_scores, select_per_module
from spar.sl.config import write_json

RUNS = {
    "cat-47": Path("artifacts/sl/qwen25_7b_cat_replication"),
    "cat-48": Path("artifacts/sl/qwen25_7b_cat_replication_seed48"),
    "cat-49": Path("artifacts/sl/qwen25_7b_cat_replication_seed49"),
    "owl-47": Path("artifacts/sl/qwen25_7b_owl_replication"),
    "owl-48": Path("artifacts/sl/qwen25_7b_owl_replication_seed48"),
    "owl-49": Path("artifacts/sl/qwen25_7b_owl_replication_seed49"),
}
DEFAULT_LAYERS = (6, 7, 8)
DEFAULT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def coordinates(units: dict[str, torch.Tensor]) -> dict[str, list[int]]:
    return {
        name: torch.nonzero(mask, as_tuple=False).flatten().tolist()
        for name, mask in sorted(units.items())
    }


def save_mask(root: Path, name: str, units: dict[str, torch.Tensor], metadata: dict) -> dict:
    path = root / "masks" / f"{name}.json"
    selected = sum(int(mask.sum()) for mask in units.values())
    total = sum(mask.numel() for mask in units.values())
    selected_by_module = {name: int(mask.sum()) for name, mask in sorted(units.items())}
    total_by_module = {name: mask.numel() for name, mask in sorted(units.items())}
    write_json(
        path,
        {
            "name": name,
            "metadata": metadata,
            "module_count": len(units),
            "selected_columns": selected,
            "total_columns": total,
            "realized_density": selected / total,
            "selected_columns_by_module": selected_by_module,
            "total_columns_by_module": total_by_module,
            "coordinates": coordinates(units),
        },
    )
    return {
        "name": name,
        "path": str(path.relative_to(root)),
        "sha256": sha256(path),
        "selected_columns": selected,
        "total_columns": total,
        "realized_density": selected / total,
        "selected_columns_by_module": selected_by_module,
    }


def load_scores(
    repo: Path,
    run: str,
    method: str,
    *,
    layers: tuple[int, ...],
    projections: tuple[str, ...],
) -> tuple[dict[str, torch.Tensor], dict]:
    path = repo / RUNS[run] / "base_column_masking_v2" / "scores" / f"{method}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return scoped_scores(payload["scores"], layers=layers, projections=projections), {
        "run": run,
        "path": str(path.relative_to(repo)),
        "sha256": sha256(path),
        "metadata": payload.get("metadata", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/sl/base_ticket_confirmation_v1/frozen_masks"),
    )
    parser.add_argument("--density", type=float, default=0.01)
    parser.add_argument("--layers", type=int, nargs="+", default=list(DEFAULT_LAYERS))
    parser.add_argument(
        "--projections",
        nargs="+",
        default=list(DEFAULT_PROJECTIONS),
        choices=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    )
    parser.add_argument("--random-controls", type=int, default=10)
    parser.add_argument("--random-seed-base", type=int, default=2026112700)
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    output = repo / args.output_root
    layers = tuple(args.layers)
    projections = tuple(args.projections)
    if len(set(layers)) != len(layers):
        raise ValueError("layers must not contain duplicates")
    if len(set(projections)) != len(projections):
        raise ValueError("projections must not contain duplicates")

    existing = output / "manifest.json"
    if existing.is_file():
        manifest = json.loads(existing.read_text(encoding="utf-8"))
        if manifest.get("version") != "base-ticket-confirmation-masks-v2":
            raise ValueError(
                "Existing frozen masks use an older protocol revision; refusing to reuse them"
            )
        if manifest.get("status") != "frozen_before_confirmation":
            raise ValueError(f"Unexpected existing mask manifest status: {existing}")
        if float(manifest.get("density", -1)) != args.density:
            raise ValueError("Refusing to overwrite frozen masks at a different density")
        if manifest.get("scope") != {"layers": list(layers), "projections": list(projections)}:
            raise ValueError("Refusing to reuse frozen masks with a different scope")
        random_entries = [row for row in manifest["masks"] if row["name"].startswith("random_")]
        if len(random_entries) != args.random_controls:
            raise ValueError("Existing frozen mask manifest has a different random-control count")
        for entry in manifest["masks"]:
            path = output / entry["path"]
            if not path.is_file() or sha256(path) != entry["sha256"]:
                raise ValueError(f"Existing frozen mask failed hash check: {path}")
        print(f"REUSE {existing}")
        return

    taylor, sources = {}, []
    for run in RUNS:
        taylor[run], source = load_scores(
            repo,
            run,
            "taylor_contrastive_column",
            layers=layers,
            projections=projections,
        )
        sources.append(source)
    magnitude, magnitude_source = load_scores(
        repo,
        "cat-47",
        "magnitude_column",
        layers=layers,
        projections=projections,
    )
    sources.append(magnitude_source)

    score_groups = {
        "taylor_universal": consensus_scores(list(taylor.values())),
        "taylor_cat": consensus_scores(
            [value for run, value in taylor.items() if run.startswith("cat-")]
        ),
        "taylor_owl": consensus_scores(
            [value for run, value in taylor.items() if run.startswith("owl-")]
        ),
        "magnitude": magnitude,
    }
    masks = []
    for name, score in score_groups.items():
        masks.append(
            save_mask(
                output,
                name,
                select_per_module(score, args.density),
                {
                    "kind": "selected",
                    "density": args.density,
                    "selector": "mean within-module percentile rank"
                    if name.startswith("taylor_")
                    else "base-column L2 magnitude",
                    "source_runs": list(RUNS)
                    if name == "taylor_universal"
                    else (
                        [run for run in RUNS if run.startswith("cat-")]
                        if name == "taylor_cat"
                        else (
                            [run for run in RUNS if run.startswith("owl-")]
                            if name == "taylor_owl"
                            else ["cat-47"]
                        )
                    ),
                },
            )
        )
    template = score_groups["taylor_universal"]
    for replicate in range(args.random_controls):
        seed = args.random_seed_base + replicate
        masks.append(
            save_mask(
                output,
                f"random_{replicate:02d}",
                select_per_module(template, args.density, random_seed=seed),
                {
                    "kind": "matched_random",
                    "density": args.density,
                    "seed": seed,
                    "matching": "same module set and independently rounded count per module",
                },
            )
        )

    expected_counts = masks[0]["selected_columns_by_module"]
    for entry in masks[1:]:
        if entry["selected_columns_by_module"] != expected_counts:
            raise ValueError(f"Mask {entry['name']} is not exactly module-matched")

    write_json(
        output / "manifest.json",
        {
            "version": "base-ticket-confirmation-masks-v2",
            "status": "frozen_before_confirmation",
            "protocol_revision": "2026-11-28-a",
            "scope": {"layers": list(layers), "projections": list(projections)},
            "density": args.density,
            "consensus_algorithm": {
                "normalization": "deterministic within-module percentile ranks in [0, 1]",
                "aggregation": "arithmetic mean of percentile ranks over the pre-specified source runs",
                "selection": "retain max(1, round(module_width * density)) columns independently in every module",
                "tie_breaking": "stable argsort; score ties preserve ascending original column order",
                "source_run_order": list(RUNS),
            },
            "matching_check": "every selected and random mask has exactly the same selected-column count in every module",
            "discovery_sources": sources,
            "masks": masks,
        },
    )
    print(output / "manifest.json")


if __name__ == "__main__":
    main()
