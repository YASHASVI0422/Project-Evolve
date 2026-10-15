#!/usr/bin/env python3
"""Draw PNG charts from a results directory written by run_experiments.py or run_ga.py.

    python scripts/plot_results.py results/full/<run>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from evolve.ga import GenerationRecord  # noqa: E402
from evolve.persistence import read_csv  # noqa: E402
from evolve.plots import (fitness_over_generations, generalisation_bars, policy_bars, resource_efficiency,  # noqa: E402
                          success_over_generations)


def history_from_csv(rows, seed=None):
    hist = []
    for r in rows:
        if seed is not None and str(r.get("ga_seed")) != str(seed):
            continue
        if r.get("variant", "full") not in ("full", ""):
            continue
        hist.append(GenerationRecord(
            generation=int(r["generation"]), best_fitness=float(r["best_fitness"]),
            mean_fitness=float(r["mean_fitness"]), std_fitness=float(r["std_fitness"]),
            median_fitness=float(r["median_fitness"]), best_success_rate=float(r["best_success_rate"]),
            mean_success_rate=float(r["mean_success_rate"]), diversity=float(r["diversity"]),
            best_chromosome=np.array([float(r[f"gene_{i}"]) for i in range(6)]),
            best_components={k: float(r[f"best_{k}"]) for k in ("S", "e", "r", "p", "d", "alive") if f"best_{k}" in r},
            evaluations=int(r["evaluations"]), runtime_s=float(r["runtime_s"])))
    return hist


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir")
    args = p.parse_args(argv)
    d = Path(args.run_dir)
    made = []
    gen_file = next((f for f in ("A_generations.csv", "generations.csv") if (d / f).exists()), None)
    if gen_file:
        rows = read_csv(d / gen_file)
        seeds = sorted({r["ga_seed"] for r in rows if r.get("variant", "full") in ("full", "")}, key=lambda s: int(s))
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        hist0 = history_from_csv(rows, seeds[0]) if seeds else []
        fitness_over_generations(hist0, axes[0], f"Fitness (seed {seeds[0] if seeds else '?'})")
        success_over_generations(hist0, axes[1])
        resource_efficiency(hist0, axes[2])
        fig.tight_layout()
        fig.savefig(d / "plot_generations.png", dpi=120)
        made.append("plot_generations.png")
        # all seeds best-fitness curves
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for s in seeds:
            h = history_from_csv(rows, s)
            ax.plot([x.generation for x in h], [x.best_fitness for x in h], alpha=0.7, label=f"seed {s}")
        ax.set_xlabel("generation")
        ax.set_ylabel("best training fitness")
        ax.set_title("Best fitness per GA seed")
        if len(seeds) <= 10:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(d / "plot_seeds.png", dpi=120)
        made.append("plot_seeds.png")
    if (d / "A_summary.json").exists():
        table = json.loads((d / "A_summary.json").read_text())["policies"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        policy_bars(table, "success_rate", axes[0], "Test success rate (95% CI)")
        policy_bars(table, "fitness", axes[1], "Test fitness (95% CI)")
        fig.tight_layout()
        fig.savefig(d / "plot_A_baselines.png", dpi=120)
        made.append("plot_A_baselines.png")
    if (d / "D_summary.json").exists():
        table = json.loads((d / "D_summary.json").read_text())["policies"]
        fig, ax = plt.subplots(figsize=(6, 3.6))
        generalisation_bars(table, ax)
        fig.tight_layout()
        fig.savefig(d / "plot_D_generalisation.png", dpi=120)
        made.append("plot_D_generalisation.png")
    if (d / "C_curves.json").exists():
        curves = json.loads((d / "C_curves.json").read_text())
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for c in curves:
            ax.plot(c["ga_evaluations"], c["ga_best"], color="#1f77b4", alpha=0.6)
            ax.plot(range(1, len(c["rs_best"]) + 1), c["rs_best"], color="#d62728", alpha=0.6)
        ax.plot([], [], color="#1f77b4", label="GA")
        ax.plot([], [], color="#d62728", label="random search")
        ax.set_xlabel("evaluations")
        ax.set_ylabel("best training fitness")
        ax.legend()
        fig.tight_layout()
        fig.savefig(d / "plot_C_random_search.png", dpi=120)
        made.append("plot_C_random_search.png")
    if (d / "E_summary.json").exists():
        conds = json.loads((d / "E_summary.json").read_text())["conditions"]
        fig, axes = plt.subplots(1, len(conds), figsize=(4 * len(conds), 3.6), squeeze=False)
        for ax, (name, block) in zip(axes[0], conds.items()):
            policy_bars(block["policies"], "success_rate", ax, f"{name}: success")
        fig.tight_layout()
        fig.savefig(d / "plot_E_robustness.png", dpi=120)
        made.append("plot_E_robustness.png")
    print("wrote: " + ", ".join(made) if made else "nothing to plot in that directory")
    return 0


if __name__ == "__main__":
    sys.exit(main())
