#!/usr/bin/env python3
"""Train the evolved policy with the custom GA (headless).

Examples
--------
    python scripts/run_ga.py --difficulty medium --generations 25 --population 30 --seed 0
    python scripts/run_ga.py --config results/my_config.json --seeds 0 1 2 --out results/ga
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dataclasses  # noqa: E402

from evolve.config import ExperimentConfig, env_config_for_difficulty  # noqa: E402
from evolve.evaluation import make_scenario_sets  # noqa: E402
from evolve.experiments import chromosome_rows, episodes_for_chromosomes, generation_rows, policy_table, train_one  # noqa: E402
from evolve.persistence import RunDir, save_chromosome  # noqa: E402
from evolve.policy import GENE_NAMES  # noqa: E402


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    cfg = ExperimentConfig.load(args.config) if args.config else ExperimentConfig()
    if args.difficulty:
        cfg = cfg.with_difficulty(args.difficulty)
    ga = cfg.ga
    if args.generations:
        ga = dataclasses.replace(ga, generations=args.generations)
    if args.population:
        ga = dataclasses.replace(ga, population_size=args.population,
                                 elitism=min(ga.elitism, args.population - 1),
                                 tournament_size=min(ga.tournament_size, args.population))
    if args.mutation is not None:
        ga = dataclasses.replace(ga, mutation_prob=args.mutation)
    if args.crossover is not None:
        ga = dataclasses.replace(ga, crossover_prob=args.crossover)
    cfg = dataclasses.replace(cfg, ga=ga)
    if args.fitness_mode:
        cfg = dataclasses.replace(cfg, fitness=dataclasses.replace(cfg.fitness, mode=args.fitness_mode))
    if args.goal_mode:
        cfg = dataclasses.replace(cfg, policy=dataclasses.replace(cfg.policy, goal_distance_mode=args.goal_mode))
    return cfg


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="ExperimentConfig JSON file")
    p.add_argument("--difficulty", choices=["easy", "medium", "hard"])
    p.add_argument("--generations", type=int)
    p.add_argument("--population", type=int)
    p.add_argument("--mutation", type=float, help="per-gene mutation probability")
    p.add_argument("--crossover", type=float, help="crossover probability")
    p.add_argument("--fitness-mode", choices=["weighted", "lexicographic"])
    p.add_argument("--goal-mode", choices=["manhattan", "bfs"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="independent GA seeds")
    p.add_argument("--out", default="results", help="results root directory")
    p.add_argument("--name", default=None, help="run directory name (default: timestamp)")
    p.add_argument("--no-test", action="store_true", help="skip evaluation on validation/test maps")
    args = p.parse_args(argv)

    cfg = build_config(args)
    sets = make_scenario_sets(cfg)
    run_dir = RunDir(args.out, "ga", args.name)
    cfg.save(run_dir.file("config.json"))
    print(f"Training on {cfg.n_train} {cfg.difficulty} maps, {cfg.ga.population_size}x{cfg.ga.generations}, seeds {args.seeds}")
    runs = []
    for seed in args.seeds:
        def cb(rec, seed=seed):
            print(f"  seed {seed} gen {rec.generation:3d}  best {rec.best_fitness:7.2f}  mean {rec.mean_fitness:7.2f}"
                  f"  success {rec.best_success_rate:.2f}  diversity {rec.diversity:.3f}")
        run = train_one(cfg, seed, sets["train"], callback=cb)
        runs.append(run)
        print(f"seed {seed}: best chromosome " + ", ".join(f"{g}={v:.3f}" for g, v in zip(GENE_NAMES, run.chromosome)))
        save_chromosome(run.chromosome, run_dir.file(f"best_seed{seed}.json"),
                        {"ga_seed": seed, "train_fitness": run.result.best_fitness.value, "config": cfg.to_dict()})
    run_dir.csv("generations.csv", generation_rows(runs))
    run_dir.csv("chromosomes.csv", chromosome_rows(runs))
    if not args.no_test:
        for split in ("val", "test"):
            rows = episodes_for_chromosomes(runs, sets[split], cfg, f"ga@{split}")
            run_dir.csv(f"{split}_episodes.csv", rows)
            t = policy_table(rows)[f"ga@{split}"]
            print(f"{split}: success {t['success_rate']['mean']:.2f} "
                  f"[{t['success_rate']['ci95_low']:.2f}, {t['success_rate']['ci95_high']:.2f}], "
                  f"fitness {t['fitness']['mean']:.1f} over {t['n_scenarios']} maps x {len(runs)} seeds")
    run_dir.write_manifest(cfg.to_dict(), {"seeds": args.seeds})
    print(f"results written to {run_dir.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
