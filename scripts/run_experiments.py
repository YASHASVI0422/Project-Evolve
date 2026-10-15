#!/usr/bin/env python3
"""Run the research experiments A-F headlessly and export CSV/JSON results.

    python scripts/run_experiments.py --quick                 # smoke run (minutes)
    python scripts/run_experiments.py --which A D E --seeds 10 # final evaluation
    python scripts/run_experiments.py --config my.json --name final

Quick runs are labelled ``*_quick`` and must not be reported as results.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evolve.config import ExperimentConfig  # noqa: E402
from evolve.experiments import quick_config, run_all  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="ExperimentConfig JSON")
    p.add_argument("--difficulty", choices=["easy", "medium", "hard"])
    p.add_argument("--which", nargs="+", default=["A", "B", "C", "D", "E", "F"], choices=list("ABCDEF"))
    p.add_argument("--seeds", type=int, help="number of independent GA seeds")
    p.add_argument("--generations", type=int)
    p.add_argument("--population", type=int)
    p.add_argument("--tuning-seeds", type=int, default=None,
                   help="GA seeds for the tuning experiments B and F (default: all seeds)")
    p.add_argument("--quick", action="store_true", help="tiny smoke configuration")
    p.add_argument("--out", default="results")
    p.add_argument("--name", default=None)
    args = p.parse_args(argv)

    cfg = ExperimentConfig.load(args.config) if args.config else ExperimentConfig(name="full")
    if args.difficulty:
        cfg = cfg.with_difficulty(args.difficulty)
    if args.seeds:
        cfg = dataclasses.replace(cfg, n_ga_seeds=args.seeds)
    ga = cfg.ga
    if args.generations:
        ga = dataclasses.replace(ga, generations=args.generations)
    if args.population:
        ga = dataclasses.replace(ga, population_size=args.population, elitism=min(ga.elitism, args.population - 1),
                                 tournament_size=min(ga.tournament_size, args.population))
    cfg = dataclasses.replace(cfg, ga=ga)
    if args.quick:
        cfg = quick_config(cfg)

    t0 = time.perf_counter()

    def progress(msg: str) -> None:
        print(f"[{time.perf_counter() - t0:7.1f}s] {msg}", flush=True)

    out = run_all(cfg, root=args.out, run_name=args.name, which=args.which, progress=progress,
                  tuning_seeds=args.tuning_seeds)
    print_summary(out)
    print(f"\nAll files written to {out['run_dir']}")
    return 0


def print_summary(out: dict) -> None:
    def fmt(t: dict) -> str:
        s, f = t["success_rate"], t["fitness"]
        return f"success {s['mean']:.2f} [{s['ci95_low']:.2f},{s['ci95_high']:.2f}]  fitness {f['mean']:6.1f} [{f['ci95_low']:6.1f},{f['ci95_high']:6.1f}]"

    if "A" in out:
        print("\n=== A: GA vs baselines (held-out test maps) ===")
        for n, t in out["A"]["policies"].items():
            print(f"  {n:16s} {fmt(t)}")
        for b, c in out["A"]["paired_fitness_ga_vs"].items():
            print(f"  GA - {b:14s} diff {c['mean_diff']:6.1f} CI [{c['ci95_low']:6.1f},{c['ci95_high']:6.1f}] "
                  f"d={c['cohen_d']:.2f} W/T/L {c['wins']}/{c['ties']}/{c['losses']} sign p={c['sign_test_p']:.3f}")
    if "B" in out:
        print("\n=== B: ablation (validation maps) ===")
        for n, t in out["B"]["variants"].items():
            print(f"  {n:16s} {fmt(t)}")
    if "C" in out:
        print(f"\n=== C: GA vs random search, budget {out['C']['budget']} (validation maps) ===")
        for n, t in out["C"]["policies"].items():
            print(f"  {n:16s} {fmt(t)}")
    if "D" in out:
        print("\n=== D: generalisation ===")
        for n, t in out["D"]["policies"].items():
            print(f"  {n:20s} {fmt(t)}")
    if "E" in out:
        print("\n=== E: robustness (test maps, perturbed rules) ===")
        for cond, block in out["E"]["conditions"].items():
            print(f"  -- {cond}")
            for n, t in block["policies"].items():
                print(f"     {n:16s} {fmt(t)}")
    if "F" in out:
        print("\n=== F: hyper-parameter sensitivity (validation maps) ===")
        for s in out["F"]["settings"]:
            v = s["val_fitness"]
            print(f"  {s['param']}={s['value']:<6} val fitness {v['mean']:6.1f} [{v['ci95_low']:6.1f},{v['ci95_high']:6.1f}] "
                  f"final diversity {s['final_diversity']:.3f}")


if __name__ == "__main__":
    sys.exit(main())
