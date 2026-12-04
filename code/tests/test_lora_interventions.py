import torch
from spar.sl.lora_interventions import (
    BranchCapture,
    BranchPatcher,
    EffectiveLoraMixer,
    Region,
    canonical_adapter_state,
    effective_lora,
)


class ToyLoraLinear(torch.nn.Module):
    def __init__(self, base, a, b, scaling=0.5):
        super().__init__()
        self.base_layer = torch.nn.Linear(base.shape[1], base.shape[0], bias=False)
        self.base_layer.weight.data.copy_(base)
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(a.shape[1], a.shape[0], bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(b.shape[1], b.shape[0], bias=False)})
        self.lora_A["default"].weight.data.copy_(a)
        self.lora_B["default"].weight.data.copy_(b)
        self.scaling = {"default": scaling}

    def forward(self, x):
        return self.base_layer(x) + self.scaling["default"] * self.lora_B["default"](
            self.lora_A["default"](x)
        )


class ToyModel(torch.nn.Module):
    def __init__(self, base, a, b):
        super().__init__()
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.down_proj = ToyLoraLinear(base, a, b)
        layers = torch.nn.ModuleList([layer])
        self.base_model = torch.nn.Module()
        self.base_model.model = torch.nn.Module()
        self.base_model.model.model = torch.nn.Module()
        self.base_model.model.model.layers = layers

    def forward(self, x):
        return self.base_model.model.model.layers[0].mlp.down_proj(x)


def state(a, b):
    prefix = "base_model.model.model.layers.0.mlp.down_proj"
    return {f"{prefix}.lora_A.weight": a, f"{prefix}.lora_B.weight": b}


def test_effective_lora_matches_materialized_update():
    x = torch.tensor([[1.0, 2.0, -1.0]])
    a = torch.tensor([[1.0, 0.0, 2.0], [0.0, -1.0, 1.0]])
    b = torch.tensor([[2.0, 0.0], [1.0, 3.0]])
    actual = effective_lora(x, a, b, 0.25)
    expected = x @ (0.25 * (b @ a)).T
    assert torch.allclose(actual, expected)


def test_alpha_one_swaps_effective_update_and_restores_hook():
    base = torch.eye(2, 3)
    target_a = torch.tensor([[1.0, 0.0, 0.0]])
    target_b = torch.tensor([[1.0], [0.0]])
    source_a = torch.tensor([[0.0, 2.0, 0.0]])
    source_b = torch.tensor([[0.0], [2.0]])
    model = ToyModel(base, target_a, target_b)
    x = torch.tensor([[1.0, 3.0, -1.0]])
    baseline = model(x)
    region = Region("test", (0,), ("down_proj",))
    with EffectiveLoraMixer(
        model,
        target_state=state(target_a, target_b),
        source_state=state(source_a, source_b),
        region=region,
        alpha=1.0,
    ):
        mixed = model(x)
    expected = x @ base.T + effective_lora(x, source_a, source_b, 0.5)
    assert torch.allclose(mixed, expected)
    assert torch.equal(model(x), baseline)


def test_interpolation_is_linear_in_effective_update():
    base = torch.eye(2, 3)
    target_a = torch.tensor([[1.0, 0.0, 0.0]])
    target_b = torch.tensor([[1.0], [0.0]])
    source_a = torch.tensor([[0.0, 2.0, 0.0]])
    source_b = torch.tensor([[0.0], [2.0]])
    model = ToyModel(base, target_a, target_b)
    x = torch.tensor([[1.0, 3.0, -1.0]])
    target_output = model(x)
    source_output = x @ base.T + effective_lora(x, source_a, source_b, 0.5)
    region = Region("test", (0,), ("down_proj",))
    with EffectiveLoraMixer(
        model,
        target_state=state(target_a, target_b),
        source_state=state(source_a, source_b),
        region=region,
        alpha=0.25,
    ):
        mixed = model(x)
    assert torch.allclose(mixed, target_output + 0.25 * (source_output - target_output))


def test_canonical_adapter_state_removes_default_component():
    tensor = torch.ones(1)
    result = canonical_adapter_state({"x.lora_A.default.weight": tensor})
    assert list(result) == ["x.lora_A.weight"]


def test_branch_capture_and_self_patch_are_exact():
    base = torch.eye(2, 3)
    a = torch.tensor([[1.0, 0.0, 0.0]])
    b = torch.tensor([[1.0], [0.0]])
    model = ToyModel(base, a, b)
    x = torch.tensor([[[1.0, 3.0, -1.0], [2.0, 0.0, 4.0]]])
    path = "base_model.model.model.layers.0.mlp.down_proj"
    baseline = model(x)
    with BranchCapture(model, [path]) as capture:
        captured_output = model(x)
    assert torch.equal(captured_output, baseline)
    assert float(capture.values[path]["reconstruction_max_abs_error"]) == 0.0
    with BranchPatcher(model, capture.values, branch="base") as patcher:
        patched = model(x)
    assert torch.equal(patched, baseline)
    assert patcher.patch_counts[path] == 1


def test_branch_patcher_replaces_only_requested_branch():
    base = torch.eye(2, 3)
    a = torch.tensor([[1.0, 0.0, 0.0]])
    b = torch.tensor([[1.0], [0.0]])
    model = ToyModel(base, a, b)
    x = torch.tensor([[[1.0, 3.0, -1.0], [2.0, 0.0, 4.0]]])
    path = "base_model.model.model.layers.0.mlp.down_proj"
    with BranchCapture(model, [path]) as capture:
        model(x)
    replacement = {path: dict(capture.values[path])}
    replacement[path]["base"] = torch.zeros_like(replacement[path]["base"])
    with BranchPatcher(model, replacement, branch="base"):
        patched = model(x)
    expected_lora = effective_lora(x, a, b, 0.5)
    assert torch.equal(patched, expected_lora)
