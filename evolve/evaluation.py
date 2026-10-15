"""Episode runner, scenario splits and policy evaluation.

A *scenario* is a ``(seed, EnvConfig)`` pair; its map is generated once
and cached.  Scenario sets for training, validation and held-out testing
are derived from :class:`evolve.config.ExperimentConfig` with disjoint seed
ranges.  Every policy is evaluated on exactly the same scenario objects,
which is what makes paired comparisons valid.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .agent import Agent, Policy
from .config import EnvConfig, ExperimentConfig, FitnessConfig, PolicyConfig
from .environment import GridMap, GridWorld, Position, generate_map
from .fitness import AggregateFitness, FitnessResult, aggregate_fitness, compute_fitness
from .ga import EvaluateFn
from .policy import N_GENES, EvolvedPolicy


@dataclass
class Scenario:
    seed: int
    env: EnvConfig
    split: str = "unspecified"
    _map: Optional[GridMap] = field(default=None, repr=False, compare=False)

    @property
    def map(self) -> GridMap:
        if self._map is None:
            self._map = generate_map(self.env, self.seed)
        return self._map

    def world(self) -> GridWorld:
        return GridWorld.from_map(self.env, self.map)

    @property
    def id(self) -> str:
        return f"{self.split}:{self.seed}"


def make_scenarios(seeds: Sequence[int], env: EnvConfig, split: str) -> List[Scenario]:
    return [Scenario(seed=s, env=env, split=split) for s in seeds]


def make_scenario_sets(cfg: ExperimentConfig, env: Optional[EnvConfig] = None) -> Dict[str, List[Scenario]]:
    """Train / validation / test scenario lists with disjoint seeds."""
    e = env or cfg.env
    return {
        "train": make_scenarios(cfg.train_seeds, e, "train"),
        "val": make_scenarios(cfg.val_seeds, e, "val"),
        "test": make_scenarios(cfg.test_seeds, e, "test"),
    }


# ----------------------------------------------------------------- episode
@dataclass
class EpisodeResult:
    scenario_id: str
    scenario_seed: int
    policy: str
    success: bool
    outcome: str
    steps: int
    step_budget: int
    remaining_energy: int
    remaining_health: int
    damage_taken: int
    resources_collected: int
    resources_total: int
    useful_energy_collected: int
    revisits: int
    fitness: float
    components: Dict[str, float]
    runtime_s: float
    error: Optional[str] = None
    trajectory: Optional[List[Position]] = None

    def to_row(self) -> Dict[str, object]:
        row = {
            "scenario_id": self.scenario_id, "scenario_seed": self.scenario_seed, "policy": self.policy,
            "success": int(self.success), "outcome": self.outcome, "steps": self.steps,
            "step_budget": self.step_budget, "remaining_energy": self.remaining_energy,
            "remaining_health": self.remaining_health, "damage_taken": self.damage_taken,
            "resources_collected": self.resources_collected, "resources_total": self.resources_total,
            "useful_energy_collected": self.useful_energy_collected, "revisits": self.revisits,
            "fitness": self.fitness, "runtime_s": self.runtime_s, "error": self.error or "",
        }
        for k, v in self.components.items():
            row[f"c_{k}"] = v
        return row


def run_episode(scenario: Scenario, policy: Policy, fitness_cfg: FitnessConfig,
                use_safety_rules: bool = True, record_trajectory: bool = False) -> EpisodeResult:
    """Run one full episode; never raises (errors are recorded as failures)."""
    world = scenario.world()
    t0 = time.perf_counter()
    error: Optional[str] = None
    try:
        Agent(world, policy, use_safety_rules=use_safety_rules).run()
    except Exception:  # noqa: BLE001 - recorded, not propagated
        error = traceback.format_exc(limit=3)
        if not world.done:
            world.done, world.outcome = True, "error"
    runtime = time.perf_counter() - t0
    fit: FitnessResult = compute_fitness(world, fitness_cfg)
    st = world.stats
    return EpisodeResult(
        scenario_id=scenario.id, scenario_seed=scenario.seed, policy=policy.name,
        success=world.success, outcome=world.outcome or "error", steps=world.steps, step_budget=world.max_steps,
        remaining_energy=world.energy, remaining_health=world.health, damage_taken=st.damage_taken,
        resources_collected=st.resources_collected, resources_total=st.resources_total,
        useful_energy_collected=st.useful_energy_collected, revisits=st.revisits,
        fitness=fit.value, components=fit.components, runtime_s=runtime, error=error,
        trajectory=list(st.trajectory) if record_trajectory else None,
    )


def fitness_of(result: EpisodeResult) -> FitnessResult:
    from .fitness import lexicographic_key
    return FitnessResult(result.fitness, result.components, lexicographic_key(result.components))


def evaluate_policy(policy: Policy, scenarios: Sequence[Scenario], fitness_cfg: FitnessConfig,
                    use_safety_rules: bool = True, record_trajectory: bool = False) -> Tuple[List[EpisodeResult], AggregateFitness]:
    results = [run_episode(s, policy, fitness_cfg, use_safety_rules, record_trajectory) for s in scenarios]
    agg = aggregate_fitness([fitness_of(r) for r in results], fitness_cfg)
    return results, agg


def make_evaluator(scenarios: Sequence[Scenario], policy_cfg: PolicyConfig, fitness_cfg: FitnessConfig) -> EvaluateFn:
    """Build the ``chromosome -> AggregateFitness`` callable the GA optimises."""

    def evaluate(chrom: np.ndarray) -> AggregateFitness:
        policy = EvolvedPolicy(chrom, policy_cfg)
        _, agg = evaluate_policy(policy, scenarios, fitness_cfg, policy_cfg.use_safety_rules)
        return agg

    return evaluate


def summarize_episodes(results: Sequence[EpisodeResult]) -> Dict[str, float]:
    """Mean metrics over a list of episodes (used in reports and the GUI)."""
    if not results:
        return {}
    n = len(results)
    return {
        "n": n,
        "success_rate": sum(r.success for r in results) / n,
        "mean_fitness": float(np.mean([r.fitness for r in results])),
        "mean_steps": float(np.mean([r.steps for r in results])),
        "mean_remaining_energy": float(np.mean([r.remaining_energy for r in results])),
        "mean_damage": float(np.mean([r.damage_taken for r in results])),
        "mean_resources_collected": float(np.mean([r.resources_collected for r in results])),
        "mean_resource_fraction": float(np.mean([r.components["r"] for r in results])),
        "mean_runtime_s": float(np.mean([r.runtime_s for r in results])),
        "failures": sum(1 for r in results if r.error),
        "outcome_dead": sum(1 for r in results if r.outcome == "dead"),
        "outcome_energy_depleted": sum(1 for r in results if r.outcome == "energy_depleted"),
        "outcome_timeout": sum(1 for r in results if r.outcome == "timeout"),
    }
