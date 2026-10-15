#!/usr/bin/env python3
"""Replay a policy on a scenario headlessly and print the trajectory.

    python scripts/replay.py --policy fixed_rule --seed 3042
    python scripts/replay.py --chromosome results/ga/<run>/best_seed0.json --seed 3042 --ascii
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evolve.baselines import BASELINE_NAMES, make_baseline  # noqa: E402
from evolve.config import ExperimentConfig  # noqa: E402
from evolve.environment import Cell  # noqa: E402
from evolve.evaluation import Scenario, run_episode  # noqa: E402
from evolve.persistence import load_chromosome  # noqa: E402
from evolve.policy import EvolvedPolicy  # noqa: E402

GLYPH = {Cell.EMPTY: ".", Cell.WALL: "#", Cell.ENERGY: "E", Cell.HAZARD: "H", Cell.ROUGH: "~"}


def ascii_map(scenario: Scenario, trajectory) -> str:
    m = scenario.map
    rows = []
    path = set(trajectory)
    for r in range(m.height):
        line = []
        for c in range(m.width):
            p = (r, c)
            if p == m.start:
                line.append("S")
            elif p == m.goal:
                line.append("G")
            elif p in path:
                line.append("*")
            else:
                line.append(GLYPH[m.cell(p)])
        rows.append("".join(line))
    return "\n".join(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=list(BASELINE_NAMES) + ["evolved"], default="evolved")
    p.add_argument("--chromosome", help="JSON file written by run_ga.py / run_experiments.py")
    p.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="medium")
    p.add_argument("--seed", type=int, default=3042, help="map seed")
    p.add_argument("--ascii", action="store_true", help="print the map with the trajectory")
    args = p.parse_args(argv)

    cfg = ExperimentConfig().with_difficulty(args.difficulty)
    scenario = Scenario(args.seed, cfg.env, "replay")
    if args.policy == "evolved":
        if not args.chromosome:
            p.error("--chromosome is required for the evolved policy")
        policy = EvolvedPolicy(load_chromosome(args.chromosome), cfg.policy)
    else:
        policy = make_baseline(args.policy)
    res = run_episode(scenario, policy, cfg.fitness, cfg.policy.use_safety_rules, record_trajectory=True)
    print(f"policy={res.policy} seed={args.seed} outcome={res.outcome} steps={res.steps}/{res.step_budget} "
          f"energy={res.remaining_energy} health={res.remaining_health} damage={res.damage_taken} "
          f"resources={res.resources_collected}/{res.resources_total} fitness={res.fitness:.1f}")
    print("components: " + ", ".join(f"{k}={v:.2f}" for k, v in res.components.items()))
    if args.ascii:
        print(ascii_map(scenario, res.trajectory or []))
    else:
        print("trajectory:", res.trajectory)
    return 0


if __name__ == "__main__":
    sys.exit(main())
