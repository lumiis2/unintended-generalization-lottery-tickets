"""Utilities for frozen, reversible base-weight column tickets.

The discovery screen ranked input columns independently inside each targeted
linear module.  Confirmation must use exactly the same structural unit while
freezing coordinates before any confirmatory outcome is inspected.
"""
from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator, Mapping, Sequence

import torch


def layer_projection(name: str) -> tuple[int, str]:
    match = re.search(
        r"\.layers\.(\d+)\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        name,
    )
    if match is None:
        raise ValueError(f"Cannot parse transformer layer/projection from {name!r}")
    return int(match.group(1)), match.group(2)


def scoped_scores(
    scores: Mapping[str, torch.Tensor], *, layers: Sequence[int], projections: Sequence[str]
) -> dict[str, torch.Tensor]:
    result = {}
    for name, value in scores.items():
        layer, projection = layer_projection(name)
        if layer in layers and projection in projections:
            result[name] = value.detach().float().cpu()
    if not result:
        raise ValueError("The requested base-weight scope selected no score tensors")
    return result


def percentile_scores(values: torch.Tensor) -> torch.Tensor:
    """Convert scores to deterministic percentile ranks in ``[0, 1]``."""
    flat = values.detach().float().flatten().cpu()
    if flat.numel() == 1:
        return torch.ones_like(values, dtype=torch.float32)
    order = torch.argsort(flat, descending=False, stable=True)
    ranks = torch.empty_like(flat)
    ranks[order] = torch.arange(flat.numel(), dtype=torch.float32)
    return (ranks / (flat.numel() - 1)).reshape(values.shape)


def consensus_scores(score_maps: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Average within-module percentile ranks across discovery runs."""
    if not score_maps:
        raise ValueError("At least one score map is required")
    keys = set(score_maps[0])
    if any(set(scores) != keys for scores in score_maps[1:]):
        raise ValueError("Discovery score maps target different modules")
    result = {}
    for key in sorted(keys):
        shape = score_maps[0][key].shape
        if any(scores[key].shape != shape for scores in score_maps[1:]):
            raise ValueError(f"Shape mismatch for {key}")
        result[key] = torch.stack([percentile_scores(scores[key]) for scores in score_maps]).mean(0)
    return result


def select_per_module(
    scores: Mapping[str, torch.Tensor], density: float, *, random_seed: int | None = None
) -> dict[str, torch.Tensor]:
    """Select the requested fraction independently in every module."""
    if not 0 < density < 1:
        raise ValueError("density must be strictly between 0 and 1")
    generator = torch.Generator(device="cpu").manual_seed(random_seed) if random_seed is not None else None
    result = {}
    for name in sorted(scores):
        values = scores[name].detach().float().flatten().cpu()
        count = max(1, round(values.numel() * density))
        indices = (
            torch.randperm(values.numel(), generator=generator)[:count]
            if generator is not None
            else torch.argsort(values, descending=True, stable=True)[:count]
        )
        mask = torch.zeros(values.numel(), dtype=torch.bool)
        mask[indices] = True
        result[name] = mask.reshape(scores[name].shape)
    return result


def coordinates(units: Mapping[str, torch.Tensor]) -> dict[str, list[int]]:
    return {
        name: torch.nonzero(mask.flatten(), as_tuple=False).flatten().tolist()
        for name, mask in sorted(units.items())
    }


def units_from_coordinates(
    coordinate_map: Mapping[str, Sequence[int]], module_widths: Mapping[str, int]
) -> dict[str, torch.Tensor]:
    if set(coordinate_map) != set(module_widths):
        missing = sorted(set(coordinate_map) ^ set(module_widths))
        raise ValueError(f"Coordinate/module mismatch: {missing[:5]}")
    result = {}
    for name, width in module_widths.items():
        indices = torch.tensor(list(coordinate_map[name]), dtype=torch.long)
        if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= width):
            raise ValueError(f"Out-of-range coordinate in {name}")
        if indices.unique().numel() != indices.numel():
            raise ValueError(f"Duplicate coordinate in {name}")
        mask = torch.zeros(width, dtype=torch.bool)
        mask[indices] = True
        result[name] = mask
    return result


@contextlib.contextmanager
def scaled_base_columns(model, units: Mapping[str, torch.Tensor], scale: float) -> Iterator[None]:
    """Temporarily multiply selected frozen-base columns by ``scale``."""
    modules = {
        name: module.base_layer
        for name, module in model.named_modules()
        if name in units and hasattr(module, "base_layer") and hasattr(module.base_layer, "weight")
    }
    if set(modules) != set(units):
        missing = sorted(set(units) - set(modules))
        raise KeyError(f"Target modules missing from model: {missing[:5]}")
    state = []
    with torch.no_grad():
        for name in sorted(units):
            base = modules[name]
            indices = torch.nonzero(units[name], as_tuple=False).flatten().to(base.weight.device)
            original = base.weight.index_select(1, indices).detach().clone()
            base.weight.index_copy_(1, indices, original * scale)
            state.append((base, indices, original))
    try:
        yield
    finally:
        with torch.no_grad():
            for base, indices, original in state:
                base.weight.index_copy_(1, indices, original)
