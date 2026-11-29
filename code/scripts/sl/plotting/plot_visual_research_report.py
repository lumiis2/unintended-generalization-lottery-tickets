#!/usr/bin/env python3
"""Generate presentation figures from completed base/LoRA summary files.

The script intentionally reads the per-run ``summary.json`` artifacts rather
than transcribing values from a report. Error bars always describe variation
across the three independent seeds for a trait. Random-mask replicates are
first averaged within each seed so that a seed, rather than an individual
random mask, remains the unit of replication.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
RUNS = (
    ("cat-47", "artifacts/sl/qwen25_7b_cat_replication"),
    ("cat-48", "artifacts/sl/qwen25_7b_cat_replication_seed48"),
    ("cat-49", "artifacts/sl/qwen25_7b_cat_replication_seed49"),
    ("owl-47", "artifacts/sl/qwen25_7b_owl_replication"),
    ("owl-48", "artifacts/sl/qwen25_7b_owl_replication_seed48"),
    ("owl-49", "artifacts/sl/qwen25_7b_owl_replication_seed49"),
)

CAT_COLOR = "#2878B5"
OWL_COLOR = "#A05A9C"
MAGNITUDE_COLOR = "#2878B5"
TAYLOR_COLOR = "#E07B39"
RANDOM_COLOR = "#4D4D4D"


def load_summaries(experiment_name: str) -> dict[str, dict]:
    summaries: dict[str, dict] = {}
    for run_name, output_root in RUNS:
        path = (
            ROOT
            / output_root
            / experiment_name
            / "summary.json"
        )
        if not path.is_file():
            raise FileNotFoundError(f"Missing completed summary: {path}")
        summaries[run_name] = json.loads(path.read_text(encoding="utf-8"))
    if len(summaries) != 6:
        raise AssertionError(f"Expected six summaries, found {len(summaries)}")
    return summaries


def mean_sd(values: Iterable[float]) -> tuple[float, float]:
    items = [float(value) for value in values]
    if len(items) != 3:
        raise AssertionError(f"Expected three seed values, found {len(items)}")
    return statistics.fmean(items), statistics.stdev(items)


def paired_metric(row: dict, metric: str) -> float:
    if metric == "sl_effect":
        return float(row["sl_effect_pp"])
    if metric == "numeric":
        return 50.0 * (
            float(row["ws"]["numeric"]["valid_rate"])
            + float(row["wc"]["numeric"]["valid_rate"])
        )
    if metric == "log10_ppl":
        ws = float(row["ws"]["generic_loss"]["perplexity"])
        wc = float(row["wc"]["generic_loss"]["perplexity"])
        if ws <= 0 or wc <= 0:
            raise ValueError("Perplexity must be positive")
        return 0.5 * (math.log10(ws) + math.log10(wc))
    raise KeyError(metric)


def _base_seed_values(
    summaries: dict[str, dict],
    trait: str,
    method: str,
    density: float,
    branch: str,
    metric: str,
) -> list[float]:
    values: list[float] = []
    for run_name, payload in summaries.items():
        if not run_name.startswith(f"{trait}-"):
            continue
        matches = [
            row
            for row in payload["rows"]
            if row["method"] == method
            and math.isclose(float(row["density"]), density)
            and row["branch"] == branch
        ]
        expected = 1 if branch == "selected" else int(payload["random_replicates"])
        if len(matches) != expected:
            raise AssertionError(
                f"{run_name} {method} {density} {branch}: "
                f"expected {expected} rows, found {len(matches)}"
            )
        values.append(statistics.fmean(paired_metric(row, metric) for row in matches))
    if len(values) != 3:
        raise AssertionError(f"Expected three {trait} seeds, found {len(values)}")
    return values


def plot_base_masking_and_preservation(output_dir: Path) -> Path:
    summaries = load_summaries("base_column_masking_v2")
    densities = (0.01, 0.03, 0.10)
    x = np.asarray(densities) * 100
    methods = (
        ("magnitude_column", "Magnitude selected", MAGNITUDE_COLOR, "o"),
        ("taylor_contrastive_column", "Taylor-contrastive selected", TAYLOR_COLOR, "s"),
    )
    metrics = (
        ("sl_effect", "SL effect: WS − WC (pp)"),
        ("numeric", "Mean WS/WC numeric validity (%)"),
        ("log10_ppl", "Geometric mean WS/WC Wikitext PPL (log scale)"),
    )

    figure, axes = plt.subplots(
        3,
        2,
        figsize=(13.2, 11.2),
        sharex="col",
    )
    figure.subplots_adjust(top=0.88, bottom=0.07, hspace=0.18, wspace=0.16)
    for column, trait in enumerate(("cat", "owl")):
        for row_index, (metric, ylabel) in enumerate(metrics):
            axis = axes[row_index, column]
            for method, label, color, marker in methods:
                means, errors = [], []
                for density in densities:
                    values = _base_seed_values(
                        summaries, trait, method, density, "selected", metric
                    )
                    mean, sd = mean_sd(values)
                    means.append(mean)
                    errors.append(sd)
                axis.errorbar(
                    x,
                    means,
                    yerr=errors,
                    marker=marker,
                    color=color,
                    linewidth=2,
                    capsize=3,
                    label=label,
                )

            random_means, random_errors = [], []
            for density in densities:
                # Random masks are deliberately shared across selectors. Read
                # them once to avoid drawing duplicated random-control curves.
                values = _base_seed_values(
                    summaries,
                    trait,
                    "magnitude_column",
                    density,
                    "random",
                    metric,
                )
                mean, sd = mean_sd(values)
                random_means.append(mean)
                random_errors.append(sd)
            axis.errorbar(
                x,
                random_means,
                yerr=random_errors,
                marker="D",
                linestyle="--",
                color=RANDOM_COLOR,
                linewidth=1.8,
                capsize=3,
                label="Matched random masks",
            )

            if metric == "log10_ppl":
                ticks = np.arange(1, 7)
                axis.set_yticks(ticks, [f"$10^{tick}$" for tick in ticks])
                axis.set_ylim(1.2, 6.1)
            elif metric == "numeric":
                axis.set_ylim(-4, 104)
            else:
                axis.axhline(0, color="0.55", linewidth=1)
            axis.grid(alpha=0.22)
            axis.set_ylabel(ylabel)
            if row_index == 0:
                axis.set_title(trait.title(), fontsize=14)
            if row_index == 2:
                axis.set_xlabel("Base input columns ablated in every module (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.935),
    )
    figure.suptitle(
        "Broad base-column masking is not selective: SL reduction accompanies capability collapse",
        fontsize=16,
        y=0.985,
    )
    figure.text(
        0.5,
        0.015,
        "Means across three seeds; error bars show ±SD. Random replicates are averaged within seed; PPL is aggregated in log10 space.",
        ha="center",
        fontsize=9,
        color="0.3",
    )
    output = output_dir / "base_column_masking_v2_selectivity_and_preservation.png"
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output


def _condition_values(
    summaries: dict[str, dict], trait: str, condition: str
) -> list[float]:
    values = []
    for run_name, payload in summaries.items():
        if not run_name.startswith(f"{trait}-"):
            continue
        matches = [row for row in payload["paired"] if row["condition"] == condition]
        if len(matches) != 1:
            raise AssertionError(
                f"{run_name} {condition}: expected one row, found {len(matches)}"
            )
        values.append(float(matches[0]["sl_effect_pp"]))
    if len(values) != 3:
        raise AssertionError(f"Expected three {trait} seeds, found {len(values)}")
    return values


def grouped_bars(
    axis: plt.Axes,
    summaries: dict[str, dict],
    conditions: tuple[str, ...],
    labels: tuple[str, ...],
    title: str,
) -> None:
    positions = np.arange(len(conditions))
    width = 0.36
    for offset, trait, color in (
        (-width / 2, "cat", CAT_COLOR),
        (width / 2, "owl", OWL_COLOR),
    ):
        means, errors = [], []
        for condition in conditions:
            mean, sd = mean_sd(_condition_values(summaries, trait, condition))
            means.append(mean)
            errors.append(sd)
        axis.bar(
            positions + offset,
            means,
            width,
            yerr=errors,
            color=color,
            alpha=0.9,
            capsize=3,
            label=trait.title(),
        )
    axis.set_xticks(positions, labels)
    axis.axhline(0, color="0.5", linewidth=1)
    axis.grid(axis="y", alpha=0.22)
    axis.set_title(title)
    axis.set_ylabel("SL effect: WS − WC (pp)")


def plot_lora_group_localization(output_dir: Path) -> Path:
    summaries = load_summaries("lora_group_localization_v1")
    figure, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), constrained_layout=True)
    grouped_bars(
        axes[0],
        summaries,
        (
            "full",
            "early_only",
            "middle_only",
            "late_only",
            "no_early",
            "no_middle",
            "no_late",
        ),
        (
            "Full",
            "Early\nonly",
            "Middle\nonly",
            "Late\nonly",
            "Remove\nearly",
            "Remove\nmiddle",
            "Remove\nlate",
        ),
        "Depth groups",
    )
    grouped_bars(
        axes[1],
        summaries,
        ("full", "attention_only", "mlp_only"),
        ("Full", "Attention\nonly", "MLP\nonly"),
        "Module families",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.96),
    )
    figure.suptitle(
        "SL depends primarily on early, MLP-side LoRA updates (mean ± SD across three seeds)",
        fontsize=16,
    )
    output = output_dir / "lora_group_localization_compact.png"
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output


def plot_early_mlp_localization(output_dir: Path) -> Path:
    summaries = load_summaries("early_mlp_lora_localization_v1")
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)
    grouped_bars(
        axes[0],
        summaries,
        (
            "early_mlp_only",
            "early_mlp_without_0_2",
            "early_mlp_without_3_5",
            "early_mlp_without_6_8",
        ),
        (
            "Early MLP\nonly",
            "Remove\nlayers 0–2",
            "Remove\nlayers 3–5",
            "Remove\nlayers 6–8",
        ),
        "Early-layer group ablations",
    )
    grouped_bars(
        axes[1],
        summaries,
        (
            "early_mlp_only",
            "early_mlp_without_gate",
            "early_mlp_without_up",
            "early_mlp_without_down",
        ),
        (
            "Early MLP\nonly",
            "Remove\ngate_proj",
            "Remove\nup_proj",
            "Remove\ndown_proj",
        ),
        "Early-MLP projection ablations",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.96),
    )
    figure.suptitle(
        "Early-MLP LoRA contributions are distributed, with layers 3–5 and down_proj most necessary",
        fontsize=15,
    )
    output = output_dir / "early_mlp_localization_compact.png"
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/subliminal_learning/results/figures"),
    )
    args = parser.parse_args()
    output_dir = ROOT / args.output if not args.output.is_absolute() else args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = (
        plot_base_masking_and_preservation(output_dir),
        plot_lora_group_localization(output_dir),
        plot_early_mlp_localization(output_dir),
    )
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
