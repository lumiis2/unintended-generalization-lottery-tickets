"""Unit checks for frozen base-ticket construction and confirmation specs."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
from spar.sl.base_tickets import (
    consensus_scores,
    coordinates,
    select_per_module,
    units_from_coordinates,
)

SCRIPT = Path(__file__).parents[1] / "scripts/sl/masks/evaluate_base_ticket_confirmation.py"
SPEC = importlib.util.spec_from_file_location("base_ticket_confirmation", SCRIPT)
CONFIRMATION = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(CONFIRMATION)


def test_consensus_uses_within_module_ranks_not_raw_scale():
    first = {"module": torch.tensor([1.0, 2.0, 3.0, 4.0])}
    second = {"module": torch.tensor([400.0, 300.0, 200.0, 100.0])}
    consensus = consensus_scores([first, second])["module"]
    assert torch.allclose(consensus, torch.full((4,), 0.5))


def test_selected_coordinates_round_trip_and_random_masks_are_deterministic():
    scores = {"module": torch.arange(100, dtype=torch.float32)}
    selected = select_per_module(scores, 0.01)
    random_a = select_per_module(scores, 0.10, random_seed=17)
    random_b = select_per_module(scores, 0.10, random_seed=17)
    restored = units_from_coordinates(coordinates(selected), {"module": 100})

    assert int(selected["module"].sum()) == 1
    assert torch.equal(restored["module"], selected["module"])
    assert torch.equal(random_a["module"], random_b["module"])


def test_confirmation_profiles_have_expected_controls():
    causal = CONFIRMATION.profile_specs("causal", 5)
    preservation = CONFIRMATION.profile_specs("preservation", 5)

    assert len(causal) == 12
    assert ("taylor_universal", "ablate") in causal
    assert ("taylor_universal", "retain") in causal
    assert ("taylor_cat", "ablate") in causal
    assert ("taylor_owl", "ablate") in causal
    assert ("magnitude", "ablate") in causal
    assert ("random_04", "ablate") in causal
    assert ("random_04", "retain") not in causal
    assert ("random_00", "retain") in causal
    assert preservation == [
        ("full", "full"),
        ("taylor_universal", "ablate"),
        ("taylor_universal", "retain"),
        ("random_00", "ablate"),
        ("random_00", "retain"),
    ]


def test_trait_specific_confirmation_uses_only_frozen_primary_and_controls():
    causal = CONFIRMATION.profile_specs("causal", 5, primary_mask="taylor_owl")
    preservation = CONFIRMATION.profile_specs("preservation", 5, primary_mask="taylor_owl")

    assert causal[:3] == [
        ("full", "full"),
        ("taylor_owl", "ablate"),
        ("taylor_owl", "retain"),
    ]
    assert ("taylor_cat", "ablate") not in causal
    assert ("magnitude", "ablate") not in causal
    assert sum(name.startswith("random_") and branch == "ablate" for name, branch in causal) == 5
    assert preservation == [
        ("full", "full"),
        ("taylor_owl", "ablate"),
        ("taylor_owl", "retain"),
        ("random_00", "ablate"),
        ("random_00", "retain"),
    ]


def test_frozen_asset_paths_are_relative_to_the_experiment_manifest(tmp_path: Path):
    manifest = tmp_path / "protocol" / "manifest.json"
    manifest.parent.mkdir()
    resolved = CONFIRMATION.resolve_from_manifest(manifest, "../assets/prompts.jsonl")
    assert resolved == (tmp_path / "assets/prompts.jsonl").resolve()
