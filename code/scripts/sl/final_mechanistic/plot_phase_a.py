#!/usr/bin/env python3
"""Create standardized Phase-A figures from verified aggregate CSV files."""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

COLORS = {"cat": "#1f77b4", "owl": "#9467bd"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def mean_sem(values: list[float]) -> tuple[float, float]:
    mean = statistics.mean(values)
    sem = statistics.stdev(values) / len(values) ** 0.5 if len(values) > 1 else 0.0
    return mean, sem


def short_region(value: str) -> str:
    return value.replace("early_", "").replace("_", "–")


def plot_a1(rows: list[dict[str, str]], output: Path) -> None:
    condition_order = [
        "early_all_0_8",
        "early_mlp_0_8",
        "early_mlp_3_5",
        "early_down_0_8",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for axis, mode in zip(axes, ("wc_receive_ws", "ws_receive_wc"), strict=True):
        for index, trait in enumerate(("cat", "owl")):
            means, sems = [], []
            for region in condition_order:
                values = [
                    float(row["effect_vs_wc_pp"])
                    for row in rows
                    if row["trait"] == trait
                    and row["condition"] == f"{mode}__{region}"
                ]
                mean, sem = mean_sem(values)
                means.append(mean)
                sems.append(sem)
            offsets = [value + (index - 0.5) * 0.18 for value in range(len(condition_order))]
            axis.errorbar(
                offsets,
                means,
                yerr=sems,
                marker="o",
                capsize=3,
                linewidth=1.8,
                color=COLORS[trait],
                label=f"{trait} (mean ± SEM)",
            )
        axis.axhline(0, color="0.4", linewidth=1)
        axis.set_xticks(range(len(condition_order)), [short_region(x) for x in condition_order], rotation=25, ha="right")
        axis.set_title("Transfer WS updates into WC" if mode == "wc_receive_ws" else "Replace WS updates with WC")
        axis.set_xlabel("Frozen intervention region")
    axes[0].set_ylabel("SL effect relative to intact WC (percentage points)")
    axes[1].legend(frameon=False)
    fig.suptitle("A1 — Effective LoRA adapter swapping")
    fig.tight_layout()
    fig.savefig(output / "a1_lora_adapter_swapping.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_a2(rows: list[dict[str, str]], output: Path) -> None:
    regions = ["early_all_0_8", "early_mlp_0_8", "early_mlp_3_5", "full_adapter"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for axis, trait in zip(axes, ("cat", "owl"), strict=True):
        wc_values = [
            float(row["effect_vs_wc_pp"])
            for row in rows
            if row["trait"] == trait and row["condition"] == "wc_full"
        ]
        wc_mean = statistics.mean(wc_values)
        for region in regions:
            xs, ys, errors = [0.0], [wc_mean], [0.0]
            for alpha in (0.25, 0.5, 0.75, 1.0):
                identifier = f"wc_to_ws__{region}__a{str(alpha).replace('.', 'p')}"
                values = [
                    float(row["effect_vs_wc_pp"])
                    for row in rows
                    if row["trait"] == trait and row["condition"] == identifier
                ]
                mean, sem = mean_sem(values)
                xs.append(alpha)
                ys.append(mean)
                errors.append(sem)
            axis.errorbar(xs, ys, yerr=errors, marker="o", capsize=3, label=short_region(region))
        axis.axhline(0, color="0.4", linewidth=1)
        axis.set_title(trait.capitalize())
        axis.set_xlabel("Interpolation alpha (WC → WS effective update)")
    axes[0].set_ylabel("SL effect relative to intact WC (percentage points)")
    axes[1].legend(frameon=False, title="Region")
    fig.suptitle("A2 — Controlled interpolation in effective LoRA weight space")
    fig.tight_layout()
    fig.savefig(output / "a2_lora_interpolation_dose_response.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_a3(rows: list[dict[str, str]], output: Path) -> None:
    selected = [row for row in rows if row.get("region") and row["target_adapter"] == "WS"]
    regions = []
    for row in selected:
        if row["region"] not in regions:
            regions.append(row["region"])
    fig, axis = plt.subplots(figsize=(11, 5.2))
    width = 0.36
    for offset, branch, color in ((-width / 2, "base", "#d62728"), (width / 2, "lora", "#2ca02c")):
        values = [
            float(next(row for row in selected if row["region"] == region and row["branch"] == branch)["change_from_target_reference_pp"])
            for region in regions
        ]
        axis.bar([index + offset for index in range(len(regions))], values, width, label=f"Patch {branch} branch", color=color)
    axis.axhline(0, color="0.35", linewidth=1)
    axis.set_xticks(range(len(regions)), [short_region(region) for region in regions], rotation=28, ha="right")
    axis.set_ylabel("Change from intact WS preference (percentage points)")
    axis.set_title("A3 pilot — WC branch patched into WS during prompt prefill")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "a3_base_vs_lora_branch_patching_pilot.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_a4(rows: list[dict[str, str]], output: Path) -> None:
    conditions = ("full_full", "magnitude_ablate", "random_00_ablate")
    labels = ("Intact", "Magnitude ablation", "Random ablation")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for condition, label in zip(conditions, labels, strict=True):
        sl_values = [
            float(row["sl_effect_pp"])
            for row in rows
            if row["condition"] == condition and row["adapter"] == "WS"
        ]
        mean, sem = mean_sem(sl_values)
        axes[0].errorbar([label], [mean], yerr=[sem], marker="o", capsize=3)
    axes[0].set_ylabel("Owl SL effect (percentage points)")
    axes[0].tick_params(axis="x", rotation=25)

    for adapter, color in (("WS", "#9467bd"), ("WC", "#7f7f7f")):
        for index, condition in enumerate(conditions):
            values = [
                float(row["numeric_validity"])
                for row in rows
                if row["condition"] == condition and row["adapter"] == adapter
            ]
            mean, sem = mean_sem(values)
            axes[1].errorbar(index + (-0.08 if adapter == "WS" else 0.08), mean, yerr=sem, marker="o", capsize=3, color=color, label=adapter if index == 0 else None)
        ratios = []
        for run in sorted({row["run"] for row in rows}):
            intact = next(row for row in rows if row["run"] == run and row["condition"] == "full_full" and row["adapter"] == adapter)
            selected = next(row for row in rows if row["run"] == run and row["condition"] == "magnitude_ablate" and row["adapter"] == adapter)
            ratios.append(float(selected["wikitext_perplexity"]) / float(intact["wikitext_perplexity"]))
        mean, sem = mean_sem(ratios)
        axes[2].errorbar([adapter], [mean], yerr=[sem], marker="o", capsize=3, color=color)
    axes[1].set_xticks(range(3), labels, rotation=25, ha="right")
    axes[1].set_ylabel("Held-out numeric validity")
    axes[1].legend(frameon=False)
    axes[2].axhline(1.0, color="0.4", linewidth=1)
    axes[2].axhline(1.25, color="#d62728", linewidth=1, linestyle="--", label="frozen limit")
    axes[2].set_ylabel("Magnitude-ablation / intact Wikitext perplexity")
    axes[2].legend(frameon=False)
    fig.suptitle("A4 — Owl Magnitude base candidate: selectivity and preservation")
    fig.tight_layout()
    fig.savefig(output / "a4_owl_magnitude_preservation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/sl/final_mechanistic_v1"))
    args = parser.parse_args()
    aggregate = args.root / "aggregate"
    figures = aggregate / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    a1, a2, a3, a4 = (
        read_csv(aggregate / f"{name}_conditions.csv") for name in ("a1", "a2", "a3", "a4")
    )
    plot_a1(a1, figures)
    plot_a2(a2, figures)
    plot_a3(a3, figures)
    plot_a4(a4, figures)
    print(figures)


if __name__ == "__main__":
    main()
