"""Reversible interventions on effective LoRA contributions.

The project stores LoRA adapters as factor pairs ``A`` and ``B`` but the
behaviorally meaningful linear update is ``DeltaW = scaling * B @ A``.  This
module swaps or interpolates *effective contributions* without modifying the
frozen base model and without interpolating A/B factors independently.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from spar.sl.lora_masks import LoraPair, lora_pairs

PROJECTIONS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class Region:
    """A pre-registered set of adapted linear modules."""

    name: str
    layers: tuple[int, ...]
    projections: tuple[str, ...]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Region:
        return cls(
            name=str(value["name"]),
            layers=tuple(int(layer) for layer in value["layers"]),
            projections=tuple(str(projection) for projection in value["projections"]),
        )

    def contains(self, path: str) -> bool:
        layer, projection = module_coordinates(path)
        return layer in self.layers and projection in self.projections


def module_coordinates(path: str) -> tuple[int, str]:
    match = re.search(
        r"\.layers\.(\d+)\..*\."
        r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        path,
    )
    if not match:
        raise ValueError(f"Unrecognised adapted module: {path}")
    return int(match.group(1)), match.group(2)


def canonical_adapter_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize PEFT's optional ``default`` adapter-name component."""
    result = {}
    for name, value in state.items():
        canonical = name.replace(".lora_A.default.weight", ".lora_A.weight").replace(
            ".lora_B.default.weight", ".lora_B.weight"
        )
        result[canonical] = value
    return result


def selected_pairs(
    target_state: dict[str, torch.Tensor],
    source_state: dict[str, torch.Tensor],
    region: Region,
) -> list[LoraPair]:
    target = canonical_adapter_state(target_state)
    source = canonical_adapter_state(source_state)
    target_pairs = {pair.path: pair for pair in lora_pairs(target)}
    source_pairs = {pair.path: pair for pair in lora_pairs(source)}
    if set(target_pairs) != set(source_pairs):
        missing_target = sorted(set(source_pairs) - set(target_pairs))
        missing_source = sorted(set(target_pairs) - set(source_pairs))
        raise ValueError(
            f"Adapter module mismatch; missing target={missing_target[:3]}, "
            f"missing source={missing_source[:3]}"
        )
    chosen = [pair for path, pair in sorted(target_pairs.items()) if region.contains(path)]
    if not chosen:
        raise ValueError(f"Region {region.name!r} selected no LoRA modules")
    for pair in chosen:
        if target[pair.a_key].shape != source[pair.a_key].shape:
            raise ValueError(f"LoRA A shape mismatch for {pair.path}")
        if target[pair.b_key].shape != source[pair.b_key].shape:
            raise ValueError(f"LoRA B shape mismatch for {pair.path}")
    return chosen


def effective_lora(
    inputs: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scaling: float,
    *,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute ``scaling * (inputs @ A.T @ B.T)`` without materialising B@A."""
    original_dtype = inputs.dtype
    hidden = F.linear(inputs.to(dtype=a.dtype), a)
    output = F.linear(hidden, b) * scaling
    return output.to(dtype=output_dtype or original_dtype)


def _adapter_scaling(module: torch.nn.Module, adapter_name: str) -> float:
    scaling = getattr(module, "scaling", None)
    if scaling is None:
        raise ValueError("PEFT module does not expose LoRA scaling")
    if isinstance(scaling, dict):
        if adapter_name not in scaling:
            raise KeyError(f"Adapter {adapter_name!r} absent from module scaling")
        return float(scaling[adapter_name])
    return float(scaling)


class EffectiveLoraMixer:
    """Temporarily mix a source adapter into a loaded target adapter.

    For selected modules the hook reconstructs the linear output as

    ``W0 x + ((1 - alpha) DeltaW_target + alpha DeltaW_source) x``.

    Therefore alpha=0 is exactly the target model and alpha=1 is an exact
    effective-update swap for that region.  Parameters are never edited.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        target_state: dict[str, torch.Tensor],
        source_state: dict[str, torch.Tensor],
        region: Region,
        alpha: float,
        adapter_name: str = "default",
    ):
        if not torch.isfinite(torch.tensor(alpha)):
            raise ValueError("alpha must be finite")
        self.model = model
        self.target_state = canonical_adapter_state(target_state)
        self.source_state = canonical_adapter_state(source_state)
        self.region = region
        self.alpha = float(alpha)
        self.adapter_name = adapter_name
        self.pairs = selected_pairs(self.target_state, self.source_state, region)
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self.call_counts: dict[str, int] = {pair.path: 0 for pair in self.pairs}
        self._modules = dict(model.named_modules())
        self._no_op = self.alpha == 0.0 or all(
            torch.equal(self.target_state[pair.a_key], self.source_state[pair.a_key])
            and torch.equal(self.target_state[pair.b_key], self.source_state[pair.b_key])
            for pair in self.pairs
        )

    def _hook(self, pair: LoraPair):
        source_a_cpu = self.source_state[pair.a_key]
        source_b_cpu = self.source_state[pair.b_key]
        target_a_cpu = self.target_state[pair.a_key]
        target_b_cpu = self.target_state[pair.b_key]
        cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}

        def hook(module, inputs, output):
            if not inputs:
                raise RuntimeError(f"No input captured for {pair.path}")
            tensor = output[0] if isinstance(output, tuple) else output
            x = inputs[0]
            self.call_counts[pair.path] += 1
            if self._no_op:
                return output
            scaling = _adapter_scaling(module, self.adapter_name)
            # PEFT commonly keeps adapter weights in float32 even when the
            # frozen model runs in bfloat16. Match PEFT's adapter compute
            # dtype rather than silently down-casting A/B to the residual
            # dtype; the result is cast back to the module-output dtype below.
            adapter_a = module.lora_A[self.adapter_name].weight
            compute_dtype = adapter_a.dtype
            cache_key = (x.device, compute_dtype)
            if cache_key not in cache:
                cache[cache_key] = (
                    source_a_cpu.to(device=x.device, dtype=compute_dtype),
                    source_b_cpu.to(device=x.device, dtype=compute_dtype),
                    target_a_cpu.to(device=x.device, dtype=compute_dtype),
                    target_b_cpu.to(device=x.device, dtype=compute_dtype),
                )
            source_a, source_b, target_a, target_b = cache[cache_key]
            source = effective_lora(
                x, source_a, source_b, scaling, output_dtype=compute_dtype
            )
            target = effective_lora(
                x, target_a, target_b, scaling, output_dtype=compute_dtype
            )
            mixed = target + self.alpha * (source - target)

            # Match PEFT's forward semantics: add the float32 adapter branch
            # to the frozen-base result, then cast back to the original output
            # dtype. Reusing ``tensor + source - target`` in bfloat16 can
            # accumulate avoidable rounding error across many swapped layers.
            base = module.base_layer(x)
            base_tensor = base[0] if isinstance(base, tuple) else base
            changed = (base_tensor.to(compute_dtype) + mixed).to(tensor.dtype)
            return (changed, *output[1:]) if isinstance(output, tuple) else changed

        return hook

    def __enter__(self) -> EffectiveLoraMixer:  # noqa: PYI034
        if self.handles:
            raise RuntimeError("EffectiveLoraMixer cannot be entered twice")
        for pair in self.pairs:
            module = self._modules.get(pair.path)
            if module is None:
                raise KeyError(f"Loaded model is missing adapter module {pair.path}")
            self.handles.append(module.register_forward_hook(self._hook(pair)))
        return self

    def __exit__(self, *_exc) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def metadata(self) -> dict[str, Any]:
        return {
            "region": self.region.name,
            "layers": list(self.region.layers),
            "projections": list(self.region.projections),
            "alpha": self.alpha,
            "selected_modules": [pair.path for pair in self.pairs],
            "selected_module_count": len(self.pairs),
            "call_counts": dict(self.call_counts),
            "parameters_modified": False,
        }


def adapter_parameter_snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if ".lora_" in name
    }


def assert_snapshot_equal(
    model: torch.nn.Module, snapshot: dict[str, torch.Tensor], *, labels: Iterable[str] = ()
) -> None:
    current = {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if ".lora_" in name
    }
    if set(current) != set(snapshot):
        raise AssertionError(f"LoRA parameter set changed after intervention: {list(labels)}")
    for name, value in current.items():
        if not torch.equal(value, snapshot[name]):
            raise AssertionError(f"LoRA parameter changed after intervention: {name}")


def peft_modules(model: torch.nn.Module, paths: Iterable[str]) -> dict[str, torch.nn.Module]:
    modules = dict(model.named_modules())
    selected = {}
    for path in paths:
        module = modules.get(path)
        if module is None or not hasattr(module, "base_layer") or not hasattr(module, "lora_A"):
            raise KeyError(f"Missing PEFT linear module: {path}")
        selected[path] = module
    return selected


class BranchCapture:
    """Capture separate base and LoRA outputs for one prefill forward pass."""

    def __init__(self, model: torch.nn.Module, paths: Iterable[str]):
        self.modules = peft_modules(model, paths)
        self.values: dict[str, dict[str, torch.Tensor]] = {}
        self.handles: list[torch.utils.hooks.RemovableHandle] = []

    def _hook(self, path: str):
        def hook(module, inputs, output):
            if path in self.values:
                raise RuntimeError(f"Module called more than once during one capture: {path}")
            total = output[0] if isinstance(output, tuple) else output
            base = module.base_layer(inputs[0]).to(total.dtype)
            lora = total - base
            reconstruction_error = float((total - (base + lora)).detach().float().abs().max())
            self.values[path] = {
                "base": base.detach().cpu(),
                "lora": lora.detach().cpu(),
                "total": total.detach().cpu(),
                "reconstruction_max_abs_error": torch.tensor(reconstruction_error),
            }

        return hook

    def __enter__(self) -> BranchCapture:  # noqa: PYI034
        for path, module in self.modules.items():
            self.handles.append(module.register_forward_hook(self._hook(path)))
        return self

    def __exit__(self, *_exc) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        missing = set(self.modules) - set(self.values)
        if missing:
            raise RuntimeError(f"No branch values captured for: {sorted(missing)}")


class BranchPatcher:
    """Replace one branch at selected modules during prompt prefill only.

    The cached branch must come from an identically tokenized batch.  Decoding
    calls with sequence length one are left untouched; the intervention acts on
    all prompt-token positions during the initial prefill.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cache: dict[str, dict[str, torch.Tensor]],
        *,
        branch: str,
    ):
        if branch not in {"base", "lora"}:
            raise ValueError(f"Unsupported branch: {branch}")
        self.branch = branch
        self.cache = cache
        self.modules = peft_modules(model, cache)
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self.patch_counts = {path: 0 for path in cache}
        self.replacement_norm_ratios: dict[str, list[float]] = {path: [] for path in cache}

    def _hook(self, path: str):
        def hook(module, inputs, output):
            total = output[0] if isinstance(output, tuple) else output
            # Generation calls the model once on the prompt and then with one
            # token at a time. Only the prefill call is aligned to the cache.
            if total.ndim != 3 or total.shape[1] <= 1:
                return output
            base = module.base_layer(inputs[0]).to(total.dtype)
            lora = total - base
            replacement = self.cache[path][self.branch].to(total.device, total.dtype)
            if replacement.shape != total.shape:
                raise ValueError(
                    f"Patch shape mismatch for {path}: {tuple(replacement.shape)} "
                    f"versus {tuple(total.shape)}"
                )
            original_branch = base if self.branch == "base" else lora
            denominator = original_branch.detach().float().norm().clamp_min(1e-12)
            self.replacement_norm_ratios[path].append(
                float(replacement.detach().float().norm() / denominator)
            )
            changed = replacement + lora if self.branch == "base" else base + replacement
            self.patch_counts[path] += 1
            return (changed, *output[1:]) if isinstance(output, tuple) else changed

        return hook

    def __enter__(self) -> BranchPatcher:  # noqa: PYI034
        for path, module in self.modules.items():
            self.handles.append(module.register_forward_hook(self._hook(path)))
        return self

    def __exit__(self, *_exc) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
