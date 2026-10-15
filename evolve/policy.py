"""The evolved policy: a six-gene weighted-feature action scorer.

Chromosome
----------
``g = (g_goal, g_res, g_haz, g_move, g_revisit, g_mob)``, each gene
constrained to ``[gene_low, gene_high]`` (default ``[0, 1]``).  Genes are
*weights*, never signs: the sign of every feature's contribution is fixed by
its semantics, so a gene value only decides *how much* the agent cares.

Features (for a candidate action ``a`` moving from ``cur`` to ``nxt``)
----------------------------------------------------------------------
benefit features (added to the score):

* ``f_goal ∈ [-1, 1]``  = ``d(cur, goal) - d(nxt, goal)`` where ``d`` is the
  Manhattan distance (``goal_distance_mode="manhattan"``, local heuristic)
  or the BFS shortest-path distance (``"bfs"``, full-map knowledge).  Moving
  one cell closer gives ``+1``, one cell further ``-1``.
* ``f_res ∈ [0, 1]``   = ``need * r`` with ``need = 1 - energy/max_energy``
  and ``r = 1`` if ``nxt`` holds a resource, ``0.5`` if the move reduces the
  Manhattan distance to the nearest *visible* resource, else ``0``.  The
  ``need`` factor makes resources unattractive at full energy, which is the
  policy-side guard against detouring for useless pickups.
* ``f_mob ∈ [0, 1]``   = (number of passable neighbours of ``nxt`` other
  than ``cur``) / 3.  Dead ends score 0, open cells 1.

cost features (subtracted from the score):

* ``f_haz ∈ [0, 1]``   = ``1`` if ``nxt`` is a hazard, else
  ``0.5 * (hazard neighbours of nxt) / 4``.
* ``f_move ∈ (0, 1]``  = ``entry_cost(nxt) / rough_cost``.
* ``f_revisit ∈ [0,1]`` = ``min(visits(nxt), cap) / cap``.

Score
-----
``score(a) = g_goal*f_goal + g_res*f_res + g_mob*f_mob
             - g_haz*f_haz - g_move*f_move - g_revisit*f_revisit``

The action with the highest score is chosen; exact ties use the global
deterministic rule (``UP, RIGHT, DOWN, LEFT``).  Only legal (and, when
enabled, safe) actions are scored, so the policy can never move into a
wall or make an invalid pickup.  Nothing in the chromosome encodes a fixed
sequence of moves: the same six numbers drive the agent on every map.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .agent import AgentState, Policy, argmax_action
from .config import PolicyConfig
from .environment import ALL_ACTIONS, Action, Cell, GridWorld, Position, bfs_distances, manhattan

GENE_NAMES: Tuple[str, ...] = (
    "goal_progress",
    "resource_preference",
    "hazard_avoidance",
    "movement_cost",
    "revisit_penalty",
    "future_mobility",
)
N_GENES = len(GENE_NAMES)
FEATURE_NAMES: Tuple[str, ...] = ("f_goal", "f_res", "f_haz", "f_move", "f_revisit", "f_mob")
# +1 for benefit features, -1 for cost features (same order as GENE_NAMES).
FEATURE_SIGNS: np.ndarray = np.array([+1.0, +1.0, -1.0, -1.0, -1.0, +1.0])


class ChromosomeError(ValueError):
    """Raised for malformed chromosomes."""


def validate_chromosome(chrom: np.ndarray, config: PolicyConfig) -> np.ndarray:
    arr = np.asarray(chrom, dtype=float)
    if arr.shape != (N_GENES,):
        raise ChromosomeError(f"chromosome must have shape ({N_GENES},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ChromosomeError("chromosome contains non-finite values")
    if np.any(arr < config.gene_low) or np.any(arr > config.gene_high):
        raise ChromosomeError(f"genes must lie in [{config.gene_low}, {config.gene_high}]")
    return arr


def chromosome_to_dict(chrom: np.ndarray) -> Dict[str, float]:
    return {n: float(v) for n, v in zip(GENE_NAMES, chrom)}


@dataclass
class FeatureVector:
    values: np.ndarray  # shape (6,), order FEATURE_NAMES

    def as_dict(self) -> Dict[str, float]:
        return {n: float(v) for n, v in zip(FEATURE_NAMES, self.values)}


def compute_features(world: GridWorld, state: AgentState, action: Action, config: PolicyConfig,
                     goal_dist: Optional[np.ndarray] = None) -> FeatureVector:
    """Compute the six normalised features for one candidate action."""
    cur = state.position
    nxt = world.next_position(action)
    cfg = world.config

    # f_goal
    if goal_dist is not None and config.goal_distance_mode == "bfs":
        d_cur, d_nxt = int(goal_dist[cur]), int(goal_dist[nxt])
        if d_cur < 0 or d_nxt < 0:  # should not happen on validated maps
            f_goal = 0.0
        else:
            f_goal = float(np.clip(d_cur - d_nxt, -1, 1))
    else:
        f_goal = float(manhattan(cur, world.goal) - manhattan(nxt, world.goal))

    # f_res
    need = 1.0 - state.energy_fraction
    cell = world.cell(nxt)
    if cell == Cell.ENERGY:
        r = 1.0
    elif state.observation.visible_energy:
        target = min(state.observation.visible_energy, key=lambda p: (manhattan(cur, p), p))
        r = 0.5 if manhattan(nxt, target) < manhattan(cur, target) else 0.0
    else:
        r = 0.0
    f_res = need * r

    # f_haz
    if cell == Cell.HAZARD:
        f_haz = 1.0
    else:
        haz_n = sum(1 for _, p in world.map_neighbors(nxt) if world.cell(p) == Cell.HAZARD)
        f_haz = 0.5 * haz_n / 4.0

    # f_move
    f_move = world.entry_cost(nxt) / float(cfg.rough_cost)

    # f_revisit
    f_revisit = min(state.visit_counts.get(nxt, 0), config.revisit_cap) / float(config.revisit_cap)

    # f_mob
    exits = sum(1 for _, p in world.map_neighbors(nxt) if p != cur)
    f_mob = min(exits, 3) / 3.0

    return FeatureVector(np.array([f_goal, f_res, f_haz, f_move, f_revisit, f_mob], dtype=float))


def score_features(chrom: np.ndarray, features: FeatureVector) -> float:
    """Signed weighted sum (see module docstring)."""
    return float(np.dot(chrom * FEATURE_SIGNS, features.values))


class EvolvedPolicy(Policy):
    """Policy parameterised by a chromosome of six non-negative weights."""

    name = "evolved"

    def __init__(self, chromosome: np.ndarray, config: Optional[PolicyConfig] = None) -> None:
        self.config = config or PolicyConfig()
        self.chromosome = validate_chromosome(chromosome, self.config)
        self.goal_dist: Optional[np.ndarray] = None
        self.last_features: Dict[Action, FeatureVector] = {}

    def reset(self, world: GridWorld) -> None:
        if self.config.goal_distance_mode == "bfs":
            self.goal_dist = bfs_distances(world.map, world.goal)
        else:
            self.goal_dist = None

    def action_scores(self, world: GridWorld, state: AgentState, legal: List[Action]) -> Dict[Action, float]:
        scores: Dict[Action, float] = {}
        self.last_features = {}
        for a in legal:
            fv = compute_features(world, state, a, self.config, self.goal_dist)
            self.last_features[a] = fv
            scores[a] = score_features(self.chromosome, fv)
        return scores

    def choose(self, world: GridWorld, state: AgentState, legal: List[Action]) -> Action:
        return argmax_action(self.action_scores(world, state, legal))

    def describe(self) -> Dict[str, float]:
        return chromosome_to_dict(self.chromosome)
