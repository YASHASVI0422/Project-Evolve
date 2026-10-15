"""Fitness functions.

Weighted fitness (default)
--------------------------
``F = w_S*S + w_e*e + w_r*r - w_p*p - w_d*d`` with defaults
``100, 20, 10, 20, 30``.  Components and their normalisation:

* ``S ∈ {0, 1}``: 1 if the goal was reached.
* ``e ∈ [0, 1]``: ``max(0, remaining_energy) / max_energy``.
* ``r ∈ [0, 1]``: ``useful_energy_collected / (resources_total * energy_value)``;
  *useful* energy is the amount actually added after clipping at
  ``max_energy``, so pickups at full energy earn nothing.  ``r = 0`` when the
  map has no resources.  Because every resource cell is consumed on first
  entry, ``r`` can never exceed 1 and cannot be farmed.
* ``p ∈ [0, 1]``: ``steps / step_budget``.
* ``d ∈ [0, 1]``: ``min(1, damage_taken / max_health)``.

The theoretical range is ``[-50, 130]``.  Success contributes 100 points,
so a successful but wasteful episode (``e=0, r=0, p=1, d=1``) still scores
``50 > 30`` (the best failed episode).  ``tests/test_fitness.py`` checks
this ordering and that no secondary component can out-weigh success.

Lexicographic fitness
---------------------
Policies are compared by the tuple ``(S, alive, -d, e, r, -p)``: survival
and goal completion first, then safety, energy efficiency, resource
collection and finally speed.  Aggregation over several scenarios averages
each component before comparing.  The weighted scalar is still reported
for interpretability.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

from .config import FitnessConfig
from .environment import GridWorld

COMPONENT_NAMES: Tuple[str, ...] = ("S", "e", "r", "p", "d", "alive")


@dataclass
class FitnessResult:
    value: float  # weighted scalar
    components: Dict[str, float]
    key: Tuple[float, ...]  # lexicographic key (higher is better)

    @property
    def success(self) -> bool:
        return self.components["S"] >= 1.0


def components_from_world(world: GridWorld) -> Dict[str, float]:
    """Compute the normalised fitness components of a finished episode."""
    cfg = world.config
    st = world.stats
    S = 1.0 if world.outcome == "success" else 0.0
    e = max(0.0, min(1.0, world.energy / cfg.max_energy))
    total_resource_energy = st.resources_total * cfg.energy_value
    r = (st.useful_energy_collected / total_resource_energy) if total_resource_energy > 0 else 0.0
    r = max(0.0, min(1.0, r))
    p = max(0.0, min(1.0, st.steps / world.max_steps))
    d = max(0.0, min(1.0, st.damage_taken / cfg.max_health))
    alive = 1.0 if world.outcome != "dead" else 0.0
    return {"S": S, "e": e, "r": r, "p": p, "d": d, "alive": alive}


def weighted_value(c: Dict[str, float], cfg: FitnessConfig) -> float:
    return (cfg.w_success * c["S"] + cfg.w_energy * c["e"] + cfg.w_resource * c["r"]
            - cfg.w_steps * c["p"] - cfg.w_damage * c["d"])


def lexicographic_key(c: Dict[str, float]) -> Tuple[float, ...]:
    return (c["S"], c["alive"], -c["d"], c["e"], c["r"], -c["p"])


def compute_fitness(world: GridWorld, cfg: FitnessConfig) -> FitnessResult:
    if not world.done:
        raise ValueError("fitness is only defined for finished episodes")
    c = components_from_world(world)
    return FitnessResult(value=weighted_value(c, cfg), components=c, key=lexicographic_key(c))


@dataclass
class AggregateFitness:
    """Fitness of a policy over a scenario set (what the GA optimises)."""

    value: float  # mean weighted fitness
    key: Tuple[float, ...]  # comparison key (mode dependent)
    components: Dict[str, float]  # mean of each component
    success_rate: float
    n_episodes: int
    per_episode: List[FitnessResult] = field(default_factory=list)

    def __lt__(self, other: "AggregateFitness") -> bool:
        return self.key < other.key


def aggregate_fitness(results: Sequence[FitnessResult], cfg: FitnessConfig) -> AggregateFitness:
    if not results:
        raise ValueError("cannot aggregate an empty result list")
    n = len(results)
    comps = {k: sum(r.components[k] for r in results) / n for k in COMPONENT_NAMES}
    value = sum(r.value for r in results) / n
    key = (value,) if cfg.mode == "weighted" else lexicographic_key(comps)
    return AggregateFitness(value=value, key=key, components=comps, success_rate=comps["S"],
                            n_episodes=n, per_episode=list(results))
