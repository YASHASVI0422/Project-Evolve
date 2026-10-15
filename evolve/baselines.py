"""Baseline policies: random, fixed-rule and A*-following.

All baselines use the same :class:`evolve.agent.Policy` contract, the same
legal-action and safety filtering, and the same environment rules as the
evolved policy, so comparisons are fair.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set

import numpy as np

from .agent import AgentState, Policy, argmax_action
from .environment import Action, Cell, GridWorld, Position, manhattan
from .search import astar, make_cost_fn


class RandomPolicy(Policy):
    """Uniformly random choice among the candidate actions (seeded)."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self, world: GridWorld) -> None:
        # Re-seed per episode from (policy seed, map seed) so paired
        # comparisons on the same scenario set are reproducible.
        self.rng = np.random.default_rng([self.seed, world.seed])

    def choose(self, world: GridWorld, state: AgentState, legal: List[Action]) -> Action:
        return legal[int(self.rng.integers(len(legal)))]


class FixedRulePolicy(Policy):
    """Hand-written priority rules (no learning, no map knowledge).

    Scores each candidate by a fixed rule list, evaluated in order:

    1. If energy < ``low_energy`` of capacity and a resource is visible,
       prefer the move that reduces the Manhattan distance to the nearest
       visible resource (+3).
    2. Prefer moves that reduce the Manhattan distance to the goal (+2),
       penalise moves that increase it (-1).
    3. Penalise hazards (-4) and rough terrain (-1).
    4. Penalise cells already visited (-2 per previous visit, capped at 3).

    Ties are broken by the global deterministic rule (enum order).
    """

    name = "fixed_rule"

    def __init__(self, low_energy: float = 0.5) -> None:
        self.low_energy = low_energy

    def action_scores(self, world: GridWorld, state: AgentState, legal: List[Action]) -> Dict[Action, float]:
        scores: Dict[Action, float] = {}
        obs = state.observation
        need_energy = state.energy_fraction < self.low_energy and obs.visible_energy
        d_goal = manhattan(state.position, world.goal)
        if need_energy:
            target = min(obs.visible_energy, key=lambda p: (manhattan(state.position, p), p))
            d_res = manhattan(state.position, target)
        for a in legal:
            nxt = world.next_position(a)
            s = 0.0
            if need_energy and manhattan(nxt, target) < d_res:
                s += 3.0
            dn = manhattan(nxt, world.goal)
            if dn < d_goal:
                s += 2.0
            elif dn > d_goal:
                s -= 1.0
            cell = world.cell(nxt)
            if cell == Cell.HAZARD:
                s -= 4.0
            elif cell == Cell.ROUGH:
                s -= 1.0
            s -= 2.0 * min(3, state.visit_counts.get(nxt, 0))
            scores[a] = s
        return scores

    def choose(self, world: GridWorld, state: AgentState, legal: List[Action]) -> Action:
        return argmax_action(self.action_scores(world, state, legal))


class AStarPolicy(Policy):
    """Follows an A* path planned on the full map.

    ``cost_model="steps"`` follows a shortest path; ``"survival"`` follows the
    cheapest path under the survival-aware cost model (see
    :mod:`evolve.search`).  If the planned action is pruned by the safety
    rules (e.g. the next cell would be lethal), the policy re-plans with
    the pruned cells blocked; if no plan exists it falls back to the first
    candidate action.  A* is a *pathfinding* baseline: it never detours for
    energy, so it may run out of energy on maps whose shortest path is
    longer than the starting energy allows.
    """

    def __init__(self, cost_model: str = "survival", hazard_weight: float = 10.0) -> None:
        self.cost_model = cost_model
        self.hazard_weight = hazard_weight
        self.name = f"astar_{cost_model}"
        self.plan: List[Action] = []
        self.plan_positions: List[Position] = []
        self.replans = 0
        self.last_stats = None

    def _plan(self, world: GridWorld, blocked: Optional[Set[Position]] = None) -> None:
        cfg = world.config
        cost_fn = make_cost_fn(world.grid, cfg.move_cost, cfg.rough_cost, cfg.hazard_damage,
                               self.cost_model, self.hazard_weight)
        scale = 1.0 if self.cost_model == "steps" else float(cfg.move_cost)
        res = astar(world.grid, world.position, world.goal, cost_fn, heuristic_scale=scale, blocked=blocked)
        self.plan = list(res.actions)
        self.plan_positions = list(res.path)
        self.last_stats = res.stats

    def reset(self, world: GridWorld) -> None:
        self.replans = 0
        self._plan(world)

    def choose(self, world: GridWorld, state: AgentState, legal: List[Action]) -> Action:
        if self.plan and self.plan_positions and self.plan_positions[0] != world.position:
            self._plan(world)  # drifted off the plan: re-plan
            self.replans += 1
        if self.plan and self.plan[0] in legal:
            self.plan_positions.pop(0)
            return self.plan.pop(0)
        # Planned move pruned (or no plan): re-plan around the pruned cells.
        pruned = {world.next_position(a) for a in world.legal_actions() if a not in legal}
        self._plan(world, blocked=pruned or None)
        self.replans += 1
        if self.plan and self.plan[0] in legal:
            self.plan_positions.pop(0)
            return self.plan.pop(0)
        self.plan, self.plan_positions = [], []
        return legal[0]


def make_baseline(name: str, seed: int = 0) -> Policy:
    """Factory used by scripts and the GUI."""
    if name == "random":
        return RandomPolicy(seed)
    if name == "fixed_rule":
        return FixedRulePolicy()
    if name == "astar_survival":
        return AStarPolicy("survival")
    if name == "astar_steps":
        return AStarPolicy("steps")
    raise ValueError(f"unknown baseline {name!r}")


BASELINE_NAMES = ("random", "fixed_rule", "astar_steps", "astar_survival")
