"""Configuration dataclasses for PROJECT EVOLVE.

Every tunable number in the simulator, the policy, the genetic algorithm and
the experiment pipeline lives here so that a run can be reproduced from a
single JSON document.  All dataclasses round-trip through ``to_dict`` /
``from_dict`` and validate themselves in ``__post_init__``.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


class ConfigError(ValueError):
    """Raised when a configuration value is invalid."""


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
@dataclass
class EnvConfig:
    """Rules and generation parameters of the grid world.

    Attributes
    ----------
    width, height:
        Grid dimensions in cells.
    wall_density:
        Fraction of interior cells that become walls before reachability
        validation.
    hazard_density:
        Fraction of free cells that become hazards.
    rough_density:
        Fraction of free cells that become rough terrain (higher move cost).
    n_energy:
        Number of energy resource cells placed on free cells.
    max_energy:
        Energy capacity of the agent; pickups are clipped to this value.
    start_energy:
        Energy at the start of an episode (<= ``max_energy``).
    max_health:
        Health capacity; the episode ends in failure when health reaches 0.
    move_cost:
        Energy cost of entering an ordinary cell.
    rough_cost:
        Energy cost of entering a rough cell.
    hazard_damage:
        Health lost when entering a hazard cell.
    energy_value:
        Energy gained from one resource cell (before clipping).
    max_steps:
        Step budget.  ``None`` means ``step_budget_factor * (width + height)``.
    step_budget_factor:
        Multiplier used when ``max_steps`` is ``None``.
    min_goal_distance:
        Minimum Manhattan distance between start and goal.
    observation_radius:
        Half-width of the square local observation window.
    """

    width: int = 15
    height: int = 15
    wall_density: float = 0.22
    hazard_density: float = 0.10
    rough_density: float = 0.08
    n_energy: int = 8
    max_energy: int = 35
    start_energy: int = 16
    max_health: int = 3
    move_cost: int = 1
    rough_cost: int = 2
    hazard_damage: int = 1
    energy_value: int = 12
    max_steps: Optional[int] = None
    step_budget_factor: int = 3
    min_goal_distance: int = 12
    observation_radius: int = 2

    def __post_init__(self) -> None:
        if self.width < 4 or self.height < 4:
            raise ConfigError("grid must be at least 4x4")
        for name in ("wall_density", "hazard_density", "rough_density"):
            v = getattr(self, name)
            if not 0.0 <= v < 1.0:
                raise ConfigError(f"{name} must be in [0, 1)")
        if self.n_energy < 0:
            raise ConfigError("n_energy must be >= 0")
        if self.max_energy <= 0 or self.start_energy <= 0:
            raise ConfigError("energy values must be positive")
        if self.start_energy > self.max_energy:
            raise ConfigError("start_energy must be <= max_energy")
        if self.max_health <= 0:
            raise ConfigError("max_health must be positive")
        if self.move_cost < 1 or self.rough_cost < self.move_cost:
            raise ConfigError("rough_cost must be >= move_cost >= 1")
        if self.hazard_damage < 0 or self.energy_value < 0:
            raise ConfigError("hazard_damage and energy_value must be >= 0")
        if self.max_steps is not None and self.max_steps < 1:
            raise ConfigError("max_steps must be >= 1")
        if self.step_budget_factor < 1:
            raise ConfigError("step_budget_factor must be >= 1")
        if self.observation_radius < 1:
            raise ConfigError("observation_radius must be >= 1")
        if self.min_goal_distance < 1:
            raise ConfigError("min_goal_distance must be >= 1")

    @property
    def step_budget(self) -> int:
        """Resolved maximum number of steps per episode."""
        if self.max_steps is not None:
            return self.max_steps
        return self.step_budget_factor * (self.width + self.height)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EnvConfig":
        return cls(**d)


DIFFICULTY_PRESETS: Dict[str, Dict[str, Any]] = {
    # Starting energy is deliberately below the typical start-goal distance so
    # that a pure path-follower must collect energy to survive.
    "easy": dict(width=12, height=12, wall_density=0.15, hazard_density=0.05,
                 rough_density=0.05, n_energy=6, max_energy=35, start_energy=20,
                 energy_value=12, min_goal_distance=8),
    "medium": dict(width=15, height=15, wall_density=0.22, hazard_density=0.10,
                   rough_density=0.08, n_energy=8, max_energy=35, start_energy=16,
                   energy_value=12, min_goal_distance=12),
    "hard": dict(width=20, height=20, wall_density=0.26, hazard_density=0.12,
                 rough_density=0.10, n_energy=10, max_energy=40, start_energy=18,
                 energy_value=12, min_goal_distance=16),
}


def env_config_for_difficulty(name: str, **overrides: Any) -> EnvConfig:
    """Build an :class:`EnvConfig` from a named preset plus overrides."""
    if name not in DIFFICULTY_PRESETS:
        raise ConfigError(f"unknown difficulty {name!r}; choose from {sorted(DIFFICULTY_PRESETS)}")
    params = dict(DIFFICULTY_PRESETS[name])
    params.update(overrides)
    return EnvConfig(**params)


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #
@dataclass
class PolicyConfig:
    """Parameters of the evolved weighted-feature policy.

    ``goal_distance_mode`` selects how the goal-progress feature measures
    distance: ``"manhattan"`` is a local heuristic that ignores walls,
    ``"bfs"`` uses the true shortest-path distance (full-map knowledge).
    ``use_safety_rules`` applies the logical safety filter from
    :mod:`evolve.knowledge` to every policy (evolved and baselines alike).
    """

    gene_low: float = 0.0
    gene_high: float = 1.0
    goal_distance_mode: str = "manhattan"
    use_safety_rules: bool = True
    revisit_cap: int = 3

    def __post_init__(self) -> None:
        if self.gene_low >= self.gene_high:
            raise ConfigError("gene_low must be < gene_high")
        if self.goal_distance_mode not in ("manhattan", "bfs"):
            raise ConfigError("goal_distance_mode must be 'manhattan' or 'bfs'")
        if self.revisit_cap < 1:
            raise ConfigError("revisit_cap must be >= 1")

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PolicyConfig":
        return cls(**d)


# --------------------------------------------------------------------------- #
# Fitness
# --------------------------------------------------------------------------- #
@dataclass
class FitnessConfig:
    """Weights of the weighted fitness function and the fitness mode.

    ``F = w_success*S + w_energy*e + w_resource*r - w_steps*p - w_damage*d``
    with the default weights 100, 20, 10, 20, 30.  ``mode`` is ``"weighted"``
    or ``"lexicographic"`` (survival > success > damage > energy > resources > steps).
    """

    w_success: float = 100.0
    w_energy: float = 20.0
    w_resource: float = 10.0
    w_steps: float = 20.0
    w_damage: float = 30.0
    mode: str = "weighted"

    def __post_init__(self) -> None:
        if self.mode not in ("weighted", "lexicographic"):
            raise ConfigError("fitness mode must be 'weighted' or 'lexicographic'")

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FitnessConfig":
        return cls(**d)


# --------------------------------------------------------------------------- #
# Genetic algorithm
# --------------------------------------------------------------------------- #
@dataclass
class GAConfig:
    """Hyper-parameters of the custom genetic algorithm."""

    population_size: int = 30
    generations: int = 25
    tournament_size: int = 3
    crossover_prob: float = 0.8
    crossover_type: str = "uniform"  # "uniform" | "arithmetic" | "one_point"
    mutation_prob: float = 0.2  # per-gene probability
    mutation_sigma: float = 0.15  # gaussian step, in gene units
    elitism: int = 2
    patience: Optional[int] = None  # stop if no improvement for N generations
    target_fitness: Optional[float] = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.population_size < 2:
            raise ConfigError("population_size must be >= 2")
        if self.generations < 1:
            raise ConfigError("generations must be >= 1")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ConfigError("tournament_size must be in [1, population_size]")
        if not 0.0 <= self.crossover_prob <= 1.0:
            raise ConfigError("crossover_prob must be in [0, 1]")
        if not 0.0 <= self.mutation_prob <= 1.0:
            raise ConfigError("mutation_prob must be in [0, 1]")
        if self.mutation_sigma < 0:
            raise ConfigError("mutation_sigma must be >= 0")
        if not 0 <= self.elitism < self.population_size:
            raise ConfigError("elitism must be in [0, population_size)")
        if self.crossover_type not in ("uniform", "arithmetic", "one_point"):
            raise ConfigError("unknown crossover_type")
        if self.patience is not None and self.patience < 1:
            raise ConfigError("patience must be >= 1")

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GAConfig":
        return cls(**d)


# --------------------------------------------------------------------------- #
# Experiment
# --------------------------------------------------------------------------- #
@dataclass
class ExperimentConfig:
    """Scenario splits plus all nested configurations of one experiment.

    Scenario seeds are derived deterministically from ``scenario_seed``:
    training seeds are ``scenario_seed + 1000 + i``, validation seeds
    ``scenario_seed + 2000 + i`` and test seeds ``scenario_seed + 3000 + i``.
    The three ranges never overlap, so held-out maps are never trained on.
    """

    name: str = "default"
    difficulty: str = "medium"
    env: EnvConfig = field(default_factory=lambda: env_config_for_difficulty("medium"))
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    fitness: FitnessConfig = field(default_factory=FitnessConfig)
    ga: GAConfig = field(default_factory=GAConfig)
    n_train: int = 16
    n_val: int = 8
    n_test: int = 24
    scenario_seed: int = 42
    n_ga_seeds: int = 10

    def __post_init__(self) -> None:
        if min(self.n_train, self.n_val, self.n_test) < 1:
            raise ConfigError("scenario counts must be >= 1")
        if max(self.n_train, self.n_val, self.n_test) > 1000:
            raise ConfigError("scenario counts must be <= 1000 to keep splits disjoint")
        if self.n_ga_seeds < 1:
            raise ConfigError("n_ga_seeds must be >= 1")

    @property
    def train_seeds(self) -> List[int]:
        return [self.scenario_seed + 1000 + i for i in range(self.n_train)]

    @property
    def val_seeds(self) -> List[int]:
        return [self.scenario_seed + 2000 + i for i in range(self.n_val)]

    @property
    def test_seeds(self) -> List[int]:
        return [self.scenario_seed + 3000 + i for i in range(self.n_test)]

    @property
    def ga_seeds(self) -> List[int]:
        return [self.ga.seed + i for i in range(self.n_ga_seeds)]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "difficulty": self.difficulty,
            "env": self.env.to_dict(),
            "policy": self.policy.to_dict(),
            "fitness": self.fitness.to_dict(),
            "ga": self.ga.to_dict(),
            "n_train": self.n_train,
            "n_val": self.n_val,
            "n_test": self.n_test,
            "scenario_seed": self.scenario_seed,
            "n_ga_seeds": self.n_ga_seeds,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        d = dict(d)
        return cls(
            name=d.get("name", "default"),
            difficulty=d.get("difficulty", "medium"),
            env=EnvConfig.from_dict(d["env"]) if "env" in d else env_config_for_difficulty(d.get("difficulty", "medium")),
            policy=PolicyConfig.from_dict(d.get("policy", {})),
            fitness=FitnessConfig.from_dict(d.get("fitness", {})),
            ga=GAConfig.from_dict(d.get("ga", {})),
            n_train=d.get("n_train", 16),
            n_val=d.get("n_val", 8),
            n_test=d.get("n_test", 24),
            scenario_seed=d.get("scenario_seed", 42),
            n_ga_seeds=d.get("n_ga_seeds", 10),
        )

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path | str) -> "ExperimentConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def with_difficulty(self, name: str, **overrides: Any) -> "ExperimentConfig":
        """Return a copy using a different difficulty preset."""
        return dataclasses.replace(self, difficulty=name, env=env_config_for_difficulty(name, **overrides))
